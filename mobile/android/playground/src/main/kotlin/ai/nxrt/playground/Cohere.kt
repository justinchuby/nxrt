package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.HubSelection
import ai.nxrt.Session
import ai.nxrt.Tensor
import ai.nxrt.Tokenizer
import android.content.Context
import java.io.File
import java.nio.file.Files
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.*

// One 100 ms frame at a time. Widen draft intervals as re-encoding gets costlier.
internal class CaptionSegment {
    data class Event(val audio: FloatArray, val final: Boolean, val consumed: Int)
    private val pcm = FloatArray(240000)
    private var count = 0
    private var quiet = 0

    fun push(frame: FloatArray): Event? {
        val silent = frame.fold(0f) { sum, x -> sum + x * x } < frame.size * 0.00000625f
        if (silent && count == 0) return null
        frame.copyInto(pcm, count)
        count += frame.size
        quiet = if (silent) quiet + frame.size else 0
        if (quiet >= 12800 || count == pcm.size) return finish()
        return if (!silent && (count == 32000 || count == 80000 || count == 160000))
            Event(pcm.copyOf(count), false, count) else null
    }

    fun finish(): Event? {
        val event = if (count < 4800) null else Event(pcm.copyOf(count - maxOf(0, quiet - 2400)), true, count)
        count = 0
        quiet = 0
        return event
    }
}

private class Cohere(private val front: Session, private val encoder: Session,
                     private val decoder: Session, private val tokenizer: Tokenizer, private val alignment: Tokenizer) {
    private val names = decoder.signature().outputs.map { it.name }
    private val cache = names.filter { it.startsWith("present.") }
        .associateWith { it.replaceFirst("present.", "past_key_values.") }

    suspend fun recognize(audio: FloatArray, start: Long?): Pair<String, List<String>> {
        val input = Tensor.floats(longArrayOf(1, audio.size.toLong()), audio)
        val features = front.run(mapOf("pcm" to input), listOf("input_features"))
        val outputs = if (start == null) listOf("last_hidden_state")
            else listOf("last_hidden_state", "word_timestamp_logits", "word_boundary_logits")
        val encoded = encoder.run(features, outputs)
        val hidden = encoded.getValue("last_hidden_state")
        val feeds = mutableMapOf("encoder_hidden_states" to hidden)
        for (key in cache.values) {
            feeds[key] = Tensor.floats(longArrayOf(1, if (".encoder." in key) 8 else 4, 0, 128), FloatArray(0))
        }
        // Auto language, verbatim transcription prompt from processor_config.json.
        var ids = longArrayOf(13764, 7, 4, 5, 221, 21)
        val generated = mutableListOf<Long>()
        repeat(192) {
            currentCoroutineContext().ensureActive()
            feeds["input_ids"] = Tensor.longs(longArrayOf(1, ids.size.toLong()), ids)
            val out = decoder.run(feeds, names)
            val scores = out.getValue("logits").toFloatArray()
            val offset = scores.size - 16384
            require(offset >= 0) { "Unexpected Nano vocabulary. Reinstall the model." }
            val id = ((offset until scores.size).maxBy { scores[it] } - offset).toLong()
            if (id == 1L) return "" to emptyList()
            if (id == 3L) {
                val phrase = tokenizer.decode(generated.toLongArray(), skipSpecialTokens = true).trim()
                if (start == null || phrase.isBlank()) return phrase to emptyList()
                return phrase to NanoAlignment.timeline(phrase, tokenizer, alignment,
                    encoded.getValue("word_timestamp_logits").toFloatArray(),
                    encoded.getValue("word_boundary_logits").toFloatArray(), start, audio.size / 160)
            }
            generated.add(id)
            ids = longArrayOf(id)
            for ((name, key) in cache) feeds[key] = out.getValue(name)
        }
        error("Nano reached its token limit. Try shorter phrases.")
    }
}

private suspend fun Context.samples(): List<FloatArray> {
    val descriptor = assets.open("starling.json").bufferedReader().use { it.readText() }
    val folder = File(cacheDir, "nxrt-caption-samples")
    val job = currentCoroutineContext().job
    return HubSelection.restore(descriptor, Downloads.ceiling).files.drop(4).map { pin ->
        job.ensureActive()
        val file = runCatching { pin.open(folder) }.getOrElse {
            pin.download(folder, checkCancelled = { job.ensureActive() })
        }
        waveform(null, file).toFloatArray() + FloatArray(32000)
    }
}

internal suspend fun Context.cohereCaptions(selection: HubSelection, root: File, host: HostAdmission,
                                           sample: Boolean, stop: Deferred<Unit>, timeline: (String) -> Unit, ready: () -> Unit,
                                           update: (String, String) -> Unit) {
    Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
        withContext(worker) {
            val files = selection.open(root)
            val audio = if (sample) samples() else null
            val dir = Files.createTempDirectory(cacheDir.toPath(), "cohere")
            try {
                // Some Android filesystems deny hard links between app directories.
                val paths = selection.files.take(4).mapIndexed { i, pin ->
                    currentCoroutineContext().ensureActive()
                    val target = dir.resolve(pin.filename)
                    try {
                        Files.createLink(target, files[i].toPath())
                    } catch (_: java.io.IOException) {
                        Files.copy(files[i].toPath(), target)
                    }
                    target.toString()
                }
                fun open(i: Int) = Session.open(paths[i], maxLoadBytes = 600_000_000, admission = host)
                withFeatures(host, "cohere_features.onnx.textproto") { front ->
                    Tokenizer(files[5].readBytes()).use { alignment ->
                    open(0).use { encoder -> open(2).use { decoder -> Tokenizer(files[4].readBytes()).use { tokenizer ->
                        val model = Cohere(front, encoder, decoder, tokenizer, alignment)
                        var stamps = emptyList<String>()
                        val segment = CaptionSegment()
                        var committed = ""
                        var compute = Duration.ZERO
                        var samples = 0L
                        suspend fun emit(event: CaptionSegment.Event?) {
                            if (event == null) return
                            currentCoroutineContext().ensureActive()
                            val start = TimeSource.Monotonic.markNow()
                            val (phrase, lines) = model.recognize(event.audio, if (event.final) samples - event.consumed else null)
                            if (lines.isNotEmpty()) {
                                stamps = (stamps + lines).takeLast(128)
                                withContext(Dispatchers.Main.immediate) { timeline(stamps.joinToString("\n")) }
                            }
                            compute += start.elapsedNow()
                            val value = listOf(committed, phrase).filter { it.isNotEmpty() }.joinToString("\n").takeLast(1600)
                            if (event.final) committed = value
                            val ratio = "%.3f".format(compute / (samples / 16000.0).seconds)
                            val summary = (if (event.final) "Final" else "Draft") + " · Compute RTF " + ratio
                            withContext(Dispatchers.Main.immediate) { update(value, summary) }
                        }
                        suspend fun push(frame: FloatArray) {
                            samples += frame.size
                            emit(segment.push(frame))
                        }
                        if (audio == null) {
                            microphone(stop, ready, ::captureBlocks).captionQueue(80).collect { push(it) }
                        } else {
                            withContext(Dispatchers.Main.immediate) { ready() }
                            val clock = TimeSource.Monotonic.markNow()
                            val pcm = audio.reduce { a, b -> a + b }
                            for (i in pcm.indices step 1600) {
                                if (stop.isCompleted) break
                                val end = minOf(i + 1600, pcm.size)
                                delay(end / 16L - clock.elapsedNow().inWholeMilliseconds)
                                push(pcm.copyOfRange(i, end))
                            }
                        }
                        emit(segment.finish())
                    } } }
                    }
                }
            } finally {
                dir.toFile().deleteRecursively()
            }
        }
    }
}

// CTC path over alternating blanks and transcript labels. Units below are
// 10 ms mel hops. Double the frame count for fast speech only when necessary.
internal object NanoAlignment {
    fun spans(labels: List<Int>, scores: FloatArray, blank: Int = 14964): List<IntRange>? {
        val width = blank + 1
        val frames = scores.size / width
        val required = labels.size + labels.zipWithNext().count { it.first == it.second }
        val split = if (required > frames) 2 else 1
        if (labels.isEmpty() || labels.any { it !in 0 until blank } ||
            scores.size % width != 0 || required > frames * split) return null
        val n = labels.size * 2 + 1
        var prior = FloatArray(n) { Float.NEGATIVE_INFINITY }
        prior[0] = 0f
        val back = ByteArray(frames * split * n)
        for (t in 0 until frames * split) {
            val row = FloatArray(n)
            for (s in 0 until n) {
                val id = if (s % 2 == 0) blank else labels[s / 2]
                var p = s
                if (s > 0 && prior[s - 1] > prior[p]) p = s - 1
                if (s >= 3 && s % 2 == 1 && id != labels[s / 2 - 1] && prior[s - 2] > prior[p]) p = s - 2
                row[s] = prior[p] + scores[t / split * width + id]
                back[t * n + s] = (s - p).toByte()
            }
            prior = row
        }
        var state = if (prior[n - 1] > prior[n - 2]) n - 1 else n - 2
        if (!prior[state].isFinite()) return null
        val result = MutableList(labels.size) { 0 until 0 }
        val step = 8 / split
        for (t in frames * split - 1 downTo 0) {
            if (state % 2 == 1) {
                val i = state / 2
                result[i] = t * step until maxOf((t + 1) * step, result[i].last + 1)
            }
            state -= back[t * n + state]
        }
        return result
    }

    // Jointly refine ordered starts and ends within 480 ms of the CTC anchors.
    fun refine(anchors: List<Int>, logits: FloatArray, length: Int): List<Int>? {
        if (length <= 0 || logits.size < length * 2) return null
        var prev = DoubleArray(length + 1)
        val links = mutableListOf<IntArray>()
        for ((i, anchor) in anchors.withIndex()) {
            val side = i % 2
            val row = DoubleArray(length + 1) { Double.NEGATIVE_INFINITY }
            val back = IntArray(length + 1)
            var best = 0
            for (j in 0..length) {
                val k = j - side * 6
                if (k < 0) continue
                if (prev[k] >= prev[best]) best = k
                if (abs(j - anchor) > 48) continue
                val x = logits[2 * minOf(j, length - 1) + side].toDouble()
                row[j] = prev[best] + minOf(0.0, x) - ln1p(exp(-abs(x))) - 0.05 * abs(j - anchor)
                back[j] = best
            }
            links.add(back)
            prev = row
        }
        var p = prev.indices.maxBy { prev[it] }
        if (!prev[p].isFinite()) return null
        val times = anchors.toMutableList()
        for (i in times.indices.reversed()) {
            times[i] = p
            p = links[i][p]
        }
        return times
    }

    fun timeline(text: String, tokenizer: Tokenizer, alignment: Tokenizer, ctc: FloatArray,
                 boundaries: FloatArray, start: Long, length: Int): List<String> {
        val letters = text.codePoints().filter { Character.isLetter(it) }.toArray()
        val cjk = letters.count { it in 0x3040..0x30ff || it in 0x3400..0x9fff || it in 0x20000..0x323af }
        val words = mutableListOf<String>()
        if (cjk * 2 > letters.size) {
            val bytes = mutableListOf<Long>()
            for (id in tokenizer.encode(text)) {
                bytes.add(id)
                val piece = tokenizer.decode(bytes.toLongArray())
                if ('\uFFFD' in piece) continue
                words.add(piece)
                bytes.clear()
            }
        } else words.addAll(text.split(Regex("\\s+")))
        val labels = mutableListOf<Int>()
        val units = mutableListOf<Pair<String, IntRange>>()
        for (word in words.filter { it.isNotBlank() }) {
            val base = labels.size
            labels.addAll(alignment.encode(word).filter { it != 14964L }.map { it.toInt() })
            if (base < labels.size) units.add(word to (base until labels.size))
        }
        val spans = spans(labels, ctc) ?: return listOf("Timing unavailable")
        val anchors = units.flatMap { (_, range) -> listOf(spans[range.first].first, spans[range.last].last + 1) }
        val times = refine(anchors, boundaries, length) ?: anchors
        fun stamp(t: Int): String {
            val cs = start / 160 + minOf(length, t)
            return "%02d:%02d.%02d".format(java.util.Locale.ROOT, cs / 6000, cs / 100 % 60, cs % 100)
        }
        return units.indices.map { stamp(times[2 * it]) + "–" + stamp(times[2 * it + 1]) + "  " + units[it].first }
    }
}
