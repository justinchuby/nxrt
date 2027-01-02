package ai.nxrt.playground

import ai.nxrt.HubInstaller
import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubSelection
import ai.nxrt.Utterances
import ai.nxrt.CaptionWindow
import ai.nxrt.Model
import ai.nxrt.SpeechModel
import android.content.Context
import java.io.File
import ai.nxrt.withUtterances
import java.util.Locale
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.*

private suspend fun SpeechModel.recognize(event: Utterances.Event): Pair<String, List<String>> {
    val caption = caption(event)
    check(caption.stop != CaptionWindow.Stop.LENGTH) { "Speech recognition reached its token limit. Try shorter phrases." }
    if (caption.stop == CaptionWindow.Stop.NO_SPEECH) return "" to emptyList()
    fun stamp(sample: Long): String {
        val rate = caption.sampleRate
        val cs = sample / rate * 100 + sample % rate * 100 / rate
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
    return HubSelection.restore(descriptor, HubInstaller.ceiling).files.drop(4).map { pin ->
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
    withContext(Dispatchers.IO) {
        val files = selection.open(root)
        val audio = if (sample) samples() else null
        require(files.size == 6) { "Reinstall all six caption model files." }
        val assets = (0..3).map { files[it] to selection.files[it].filename } +
            listOf(files[4] to "tokenizer.json", files[5] to "alignment_tokenizer.json")
        val directory = Stage.assemble("nanoFeatures/paired.json", assets)
        try {
            utteranceCaptions(directory, "captions", 600_000_000, host, audio?.reduce { a, b -> a + b },
                              stop, timeline, ready, update)
        } finally {
            directory.deleteRecursively()
        }
    }
}

internal suspend fun Context.utteranceCaptions(path: File, entry: String, limit: Long, host: ConcurrencyLimiter,
                                              audio: FloatArray?, stop: Deferred<Unit>, timeline: (String) -> Unit,
                                              ready: () -> Unit, update: (String, String) -> Unit) {
    Model.withInspected(path.absolutePath, limit, host) { owner ->
        owner.withUtterances(entry, sampleRate = 16000, maxSamples = 960000) { model, segment ->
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
                val ratio = "%.3f".format(compute / (event.endExclusive.toDouble() / event.sampleRate).seconds)
                val summary = (if (event.final) "Final" else "Draft") + " · Compute RTF " + ratio
                withContext(Dispatchers.Main.immediate) { update(value, summary) }
            }
            if (audio == null) {
                microphone(stop, ready, ::captureBlocks).captionQueue(80).collect { segment.consume(it, ::emit) }
            } else {
                withContext(Dispatchers.Main.immediate) { ready() }
                val clock = TimeSource.Monotonic.markNow()
                val pcm = audio
                for (i in pcm.indices step 1600) {
                    if (stop.isCompleted) break
                    val end = minOf(i + 1600, pcm.size)
                    delay(end / 16L - clock.elapsedNow().inWholeMilliseconds)
                    segment.consume(pcm.copyOfRange(i, end), ::emit)
                }
            }
            emit(segment.finish())
        }
    }
}
