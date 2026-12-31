package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubSelection
import ai.nxrt.Utterances
import ai.nxrt.CaptionWindow
import ai.nxrt.Model
import ai.nxrt.SpeechModel
import ai.nxrt.SpeechOptions
import android.content.Context
import java.io.File
import java.util.concurrent.Executors
import java.util.Locale
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.single

internal fun captionSegmenter(): Utterances {
    val policy = checkNotNull(Utterances::class.java.getResourceAsStream("/nanoFeatures/utterances.json")) {
        "Missing bundled utterance policy."
    }.use { it.readBytes() }
    return Utterances(policy, sampleRate = 16000, maxSamples = 240000)
}

private suspend fun SpeechModel.recognize(event: Utterances.Event): Pair<String, List<String>> {
    val options = SpeechOptions(16000, 240000, origin = event.start, timing = event.final,
        queueItems = 1, inputBytes = event.audio.size * Float.SIZE_BYTES)
    val caption = captions(flowOf(event.audio), options).single()
    check(caption.stop != CaptionWindow.Stop.LENGTH) { "Nano reached its token limit. Try shorter phrases." }
    if (caption.stop == CaptionWindow.Stop.NO_SPEECH) return "" to emptyList()
    fun stamp(sample: Long): String {
        val cs = sample / 160
        return "%02d:%02d.%02d".format(Locale.ROOT, cs/6000, cs/100%60, cs%100)
    }
    return caption.transcript.trim() to caption.units.orEmpty().map {
        "${stamp(it.start)}–${stamp(it.endExclusive)}  ${it.text}"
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

internal suspend fun Context.cohereCaptions(selection: HubSelection, root: File, host: ConcurrencyLimiter,
                                           sample: Boolean, stop: Deferred<Unit>, timeline: (String) -> Unit, ready: () -> Unit,
                                           update: (String, String) -> Unit) {
    Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
        withContext(worker) {
            val files = selection.open(root)
            val audio = if (sample) samples() else null
            require(files.size == 6) { "Reinstall all six caption model files." }
            val assets = (0..3).map { files[it] to selection.files[it].filename } +
                listOf(files[4] to "tokenizer.json", files[5] to "alignment_tokenizer.json")
            val directory = Stage.assemble("nanoFeatures/paired.json", assets)
            try {
                Model.inspect(directory.absolutePath, 600_000_000, host).use { owner ->
                    val model = owner.prepareSpeech()
                    var stamps = emptyList<String>()
                    var committed = ""
                    var compute = Duration.ZERO
                    suspend fun emit(event: Utterances.Event?) {
                        if (event == null) return
                        currentCoroutineContext().ensureActive()
                        val start = TimeSource.Monotonic.markNow()
                        val (phrase, lines) = model.recognize(event)
                        if (lines.isNotEmpty()) {
                            stamps = (stamps + lines).takeLast(128)
                            withContext(Dispatchers.Main.immediate) { timeline(stamps.joinToString("\n")) }
                        }
                        compute += start.elapsedNow()
                        val value = listOf(committed, phrase).filter { it.isNotEmpty() }.joinToString("\n").takeLast(1600)
                        if (event.final) committed = value
                        val ratio = "%.3f".format(compute / (event.endExclusive / 16000.0).seconds)
                        val summary = (if (event.final) "Final" else "Draft") + " · Compute RTF " + ratio
                        withContext(Dispatchers.Main.immediate) { update(value, summary) }
                    }
                    captionSegmenter().use { segment ->
                        suspend fun push(frame: FloatArray) {
                            if (frame.size <= segment.packetLimit) {
                                emit(segment.push(frame))
                            } else {
                                for (i in frame.indices step segment.packetLimit) {
                                    emit(segment.push(frame.copyOfRange(i, minOf(i + segment.packetLimit, frame.size))))
                                }
                            }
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
                    }
                }
            } finally {
                directory.deleteRecursively()
            }
        }
    }
}
