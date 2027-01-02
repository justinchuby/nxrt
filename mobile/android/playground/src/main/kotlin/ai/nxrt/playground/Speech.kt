package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Model
import ai.nxrt.CTCModel
import ai.nxrt.resampledPCM
import ai.nxrt.Tensor
import android.content.Context
import android.media.AudioFormat
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.SystemClock.elapsedRealtimeNanos
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.withResumed
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

private class Recording(val samples: FloatArray, val rate: Int)

internal suspend fun Context.waveform(uri: Uri?, sample: File? = null): Tensor {
    val pcm = recording(uri, sample, fixedRate = true).samples
    return Tensor.floats(longArrayOf(1, pcm.size.toLong()), pcm)
}

private suspend fun Context.recording(uri: Uri?, sample: File?, fixedRate: Boolean): Recording {
    val formatHelp = if (fixedRate) "Choose a mono 16 kHz PCM16 WAV recording from 0.1 to 10 seconds."
        else "Choose a mono PCM16 WAV at 8–96 kHz from 0.1 to 10 seconds."
    val extractor = MediaExtractor()
    try {
        val source = if (sample != null) android.content.res.AssetFileDescriptor(
            android.os.ParcelFileDescriptor.open(sample, android.os.ParcelFileDescriptor.MODE_READ_ONLY), 0, sample.length())
            else if (uri == null) assets.openFd("brother.wav")
            else requireNotNull(contentResolver.openAssetFileDescriptor(uri, "r")) { formatHelp }
        source.use { extractor.setDataSource(it) }
        require(extractor.trackCount == 1) { formatHelp }
        val format = extractor.getTrackFormat(0)
        val rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        require(format.getString(MediaFormat.KEY_MIME) == MediaFormat.MIMETYPE_AUDIO_RAW &&
            format.getInteger(MediaFormat.KEY_CHANNEL_COUNT) == 1 &&
            rate in 8000..96000 && (!fixedRate || rate == 16000) &&
            format.containsKey(MediaFormat.KEY_PCM_ENCODING) &&
            format.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_16BIT) { formatHelp }
        extractor.selectTrack(0)
        val limit = rate * (if (sample == null) 10 else 15) * Short.SIZE_BYTES
        val pcm = ByteBuffer.allocate(limit).order(ByteOrder.LITTLE_ENDIAN)
        var size = 0
        while (extractor.sampleTrackIndex >= 0) {
            currentCoroutineContext().ensureActive()
            require(size < pcm.capacity()) { formatHelp }
            pcm.clear()
            val n = extractor.readSampleData(pcm, size)
            require(n in 1..(pcm.capacity() - size)) { formatHelp }
            size += n
            if (!extractor.advance()) break
        }
        require(size in ((rate + 9) / 10 * Short.SIZE_BYTES)..limit && size % 2 == 0) { formatHelp }
        pcm.flip()
        pcm.limit(size)
        val samples = FloatArray(size / 2) { pcm.short / 32768f }
        return Recording(samples, rate)
    } finally {
        extractor.release()
    }
}

internal class SpeechTiming(
    frames: Long,
    val inputNs: Long,
    val preparationNs: Long,
    val recognitionNs: Long,
    val cleanupNs: Long,
    rate: Int = 16000
) {
    val audioSeconds = frames.toDouble() / rate
    val elapsedNs = inputNs + preparationNs + recognitionNs + cleanupNs
    val realTimeFactor = elapsedNs / 1e9 / audioSeconds

    fun summary(): String {
        fun ms(ns: Long) = "%.1f".format(ns / 1e6)
        val ratio = "%.3f".format(realTimeFactor)
        return """
            Audio ${(audioSeconds * 1000).roundToInt()} ms · total ${ms(elapsedNs)} ms · RTF $ratio
            Input and verification ${ms(inputNs)} ms · preparation ${ms(preparationNs)} ms
            Recognition ${ms(recognitionNs)} ms · cleanup ${ms(cleanupNs)} ms
        """.trimIndent()
    }
}

internal class Transcript(val text: String, val timing: SpeechTiming? = null, val samples: Int = 0)

internal sealed class CTCSource(val maxSamples: Int, val rate: Int) {
    class Catalog(val pin: HubArtifact, val root: File) : CTCSource(160000, 16000)
    class Package(val resolve: () -> File, val entry: String?, val limit: Long, cap: Int, rate: Int) : CTCSource(cap, rate)

    fun open() = when (this) {
        is Catalog -> pin.open(root)
        is Package -> resolve()
    }

    fun checkClip(samples: Long) {
        require(samples <= maxSamples) { "This entry accepts up to $maxSamples samples. Choose a shorter recording." }
    }
}

internal suspend fun <T> Context.withRecognizer(source: CTCSource, file: File, host: ai.nxrt.ConcurrencyLimiter,
                                                block: suspend (CTCModel) -> T): T = when (source) {
    is CTCSource.Package -> Model.withInspected(file.absolutePath, source.limit, host) {
        block(it.prepareCTC(source.entry))
    }
    is CTCSource.Catalog -> withCTC(file, host, block)
}

internal suspend fun Context.transcribe(uri: Uri?, source: CTCSource, host: ai.nxrt.ConcurrencyLimiter): Transcript {
    val start = elapsedRealtimeNanos()
    val clip = recording(uri, null, fixedRate = false)
    val count = (clip.samples.size.toLong() * source.rate + clip.rate / 2) / clip.rate
    source.checkClip(count)
    val pcm = if (source.rate == clip.rate) clip.samples else {
        val converted = FloatArray(count.toInt())
        var offset = 0
        flow {
            for (start in clip.samples.indices step 16000) {
                emit(clip.samples.copyOfRange(start, minOf(start + 16000, clip.samples.size)))
            }
        }.resampledPCM(clip.rate, source.rate).collect { block ->
            block.copyInto(converted, offset)
            offset += block.size
        }
        check(offset == converted.size) { "Incomplete audio conversion." }
        converted
    }
    val signal = Tensor.floats(longArrayOf(1, count), pcm)
    val model = source.open()
    val ready = elapsedRealtimeNanos()
    currentCoroutineContext().ensureActive()
    val (text, prepared, recognized) = withRecognizer(source, model, host) { recognizer ->
        val prepared = elapsedRealtimeNanos()
        currentCoroutineContext().ensureActive()
        val text = recognizer.transcribe(signal, source.rate)
        Triple(text, prepared, elapsedRealtimeNanos())
    }
    currentCoroutineContext().ensureActive()
    return Transcript(text, SpeechTiming(signal.shape[1], ready - start, prepared - ready,
        recognized - prepared, elapsedRealtimeNanos() - recognized, source.rate))
}

internal suspend fun <T> Context.withCTC(graph: File, host: ai.nxrt.ConcurrencyLimiter,
                                         block: suspend (CTCModel) -> T): T {
    return withBundled("nemo/ctc", listOf(graph to "model.onnx"), 30_000_000, host) {
        block(it.prepareCTC())
    }
}

@Composable
internal fun SpeechLab(source: CTCSource, lifecycle: Lifecycle, idle: Boolean,
                      openStory: ((String) -> Unit)?, openTicket: ((String) -> Unit)?,
                      start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    var transcript by remember { mutableStateOf<Transcript?>(null) }
    var credits by remember { mutableStateOf(false) }
    var recording by remember { mutableStateOf<Job?>(null) }
    var finish by remember { mutableStateOf<CompletableDeferred<Unit>?>(null) }
    var draft by remember { mutableStateOf<String?>(null) }
    var denied by remember { mutableStateOf(false) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) recording?.cancel()
            if (event == Lifecycle.Event.ON_STOP) transcript = null
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            recording?.cancel()
        }
    }
    val host = LocalAdmission.current
    fun stream(sample: Boolean) {
        start {
            transcript = null
            draft = null
            val stop = CompletableDeferred<Unit>()
            recording = currentCoroutineContext().job
            try {
                lifecycle.withResumed { Unit }
                context.streamSpeech(source, host, sample, stop, ready = {
                    finish = stop
                    draft = if (sample) "Streaming sample…" else "Listening…"
                }) { text, samples, final ->
                    if (final) transcript = Transcript(text, samples = samples)
                    else draft = "Draft · ${samples / source.rate} s · $text"
                }
            } finally {
                recording = null
                finish = null
                draft = null
            }
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
        denied = !allowed
        if (allowed && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) stream(false)
    }
    fun predict(uri: Uri?) {
        start {
            transcript = null
            transcript = withContext(Dispatchers.IO) { context.transcribe(uri, source, host) }
        }
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) predict(uri)
    }
    Text(if (source is CTCSource.Catalog) "English transcription · CPU" else "Speech recognition", style = MaterialTheme.typography.titleMedium)
    Text("Mono 8–96 kHz PCM16 WAV · ${source.rate} Hz model · ${(source.rate + 9) / 10}–${source.maxSamples} samples. Recordings stay on this device.")
    Button({ predict(null) }, enabled = idle) { Text("Transcribe sample") }
    OutlinedButton({ picker.launch(arrayOf("audio/*")) }, enabled = idle) { Text("Choose WAV") }
    Text("Each draft reprocesses the whole utterance. Recording stops at ${source.maxSamples.toDouble() / source.rate} seconds.")
    if (recording == null) {
        OutlinedButton({ stream(true) }, enabled = idle) { Text("Stream sample") }
        OutlinedButton({ permission.launch(android.Manifest.permission.RECORD_AUDIO) }, enabled = idle) {
            Text("Start microphone")
        }
    } else {
        if (finish != null) {
            Button({
                finish?.complete(Unit)
                finish = null
            }) { Text("Finish utterance") }
        }
        Text(if (finish == null && draft != null) "Finalizing…" else draft ?: "Preparing audio…")
    }
    if (denied) Text("Microphone access denied. Allow it in Settings or choose a WAV.")
    transcript?.let {
        Text(it.text.ifEmpty { "No speech detected" })
        if (it.text.isNotBlank()) {
            if (openTicket != null) {
                Button({ openTicket(it.text) }, enabled = idle) { Text("Use transcript as ticket") }
            }
            if (openStory != null) {
                Button({ openStory(it.text) }, enabled = idle) { Text("Use transcript in story") }
            }
            KeepText(it.text, idle)
        }
        if (it.timing != null) {
            Text(it.timing.summary())
            Text("Includes model loading. RTF below 1 means processing took less time than the audio duration.",
                style = MaterialTheme.typography.bodySmall)
        } else Text("Final · ${it.samples * 1000L / source.rate} ms")
    }
    TextButton({ credits = !credits }) { Text("Credits") }
    if (credits) {
        Text(remember { context.assets.open("Speech-Credits.txt").bufferedReader().use { it.readText() } })
    }
}

// Keep both a duration limit and the original PCM allocation ceiling.
internal fun ai.nxrt.SpeechCapability.supportedWindow() =
    sampleRate in 8000..192000 && windowSamples in 1..minOf(960000, 60 * sampleRate)

internal suspend fun Context.transcribePackage(
    file: File, uri: Uri?, host: ai.nxrt.ConcurrencyLimiter, limit: Long,
    language: String? = null, mode: String? = null, timing: Boolean = false, entry: String? = null
): String {
    val clip = withContext(Dispatchers.IO) { recording(uri, null, fixedRate = false) }
    // One second per send stays under the SDK input queue byte limit.
    val packets = flow {
        for (start in clip.samples.indices step clip.rate) {
            emit(clip.samples.copyOfRange(start, minOf(start + clip.rate, clip.samples.size)))
        }
    }
    return recognizePackage(file, host, limit, language, mode, timing, packets, entry, clip.rate)
}

internal suspend fun recognizePackage(
    file: File, host: ai.nxrt.ConcurrencyLimiter, limit: Long,
    language: String?, mode: String?, timing: Boolean, packets: Flow<FloatArray>, entry: String? = null, inputRate: Int = 16000,
    update: (suspend (String) -> Unit)? = null
): String = ai.nxrt.Model.withInspected(file.absolutePath, limit, host) { model ->
    val capability = model.speechCapability(entry)
    require(capability != null && capability.supportedWindow()) {
        "Missing speech entry or unsupported rate or window. Inspect the package again."
    }
    val speech = model.prepareSpeech(entry)
    var transcript = ""
    val options = capability.options(inputSampleRate = inputRate).copy(language = language, mode = mode, timing = timing)
    speech.captions(packets, options).collect { window ->
        val lines = mutableListOf<String>()
        val suffix = if (window.stop == ai.nxrt.CaptionWindow.Stop.LENGTH) " [length limit]" else ""
        lines.add(window.transcript + suffix)
        if (timing) for (unit in window.units.orEmpty()) {
            val rate = window.sampleRate.toDouble()
            lines.add(String.format(java.util.Locale.ROOT, "[%.3f–%.3f s] %s",
                unit.start / rate, unit.endExclusive / rate, unit.text))
        }
        val line = lines.filter { it.isNotEmpty() }.joinToString("\n")
        if (line.isNotEmpty()) {
            if (transcript.isNotEmpty()) transcript += "\n"
            transcript += line
            if (update != null) {
                transcript = transcript.takeLast(4096).dropWhile { it.isLowSurrogate() }
                update(transcript)
            }
        }
    }
    transcript.ifEmpty { "No speech detected" }
}

@Composable
private fun SpeechChoice(label: String, choices: List<String>, selected: String?, default: String,
                         idle: Boolean, select: (String?) -> Unit) {
    if (choices.isEmpty()) return
    var expanded by remember { mutableStateOf(false) }
    androidx.compose.foundation.layout.Box {
        OutlinedButton({ expanded = true }, enabled = idle) { Text("$label · ${selected ?: default}") }
        DropdownMenu(expanded, { expanded = false }) {
            DropdownMenuItem({ Text(default) }, { expanded = false; select(null) })
            for (value in choices) {
                DropdownMenuItem({ Text(value) }, { expanded = false; select(value) })
            }
        }
    }
}

@Composable
internal fun PackageSpeech(entry: String?, capability: ai.nxrt.SpeechCapability, lifecycle: Lifecycle,
                           open: () -> File, limit: Long, idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    var captions by remember { mutableStateOf<String?>(null) }
    var language by remember { mutableStateOf<String?>(null) }
    var mode by remember { mutableStateOf<String?>(null) }
    var timing by remember { mutableStateOf(false) }
    var active by remember { mutableStateOf<Job?>(null) }
    var finish by remember { mutableStateOf<CompletableDeferred<Unit>?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) active?.cancel()
            if (event == Lifecycle.Event.ON_STOP) captions = null
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); active?.cancel() }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (!granted) captions = "Allow microphone access in Settings or choose a WAV."
        else if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) start {
            active = currentCoroutineContext().job
            captions = null
            try {
                lifecycle.withResumed { Unit }
                val file = withContext(Dispatchers.IO) { open() }
                val stop = CompletableDeferred<Unit>()
                val packets = context.microphone(stop, { finish = stop }, ::captureBlocks).captionQueue()
                captions = recognizePackage(file, host, limit, language, mode, timing, packets, entry) { text ->
                    withContext(Dispatchers.Main.immediate) { captions = text }
                }
            } finally {
                finish = null
                active = null
            }
        }
    }
    fun run(uri: Uri?) = start {
        captions = null
        val file = withContext(Dispatchers.IO) { open() }
        captions = context.transcribePackage(file, uri, host, limit, language, mode, timing, entry)
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) run(uri)
    }
    Text("Mono PCM16 WAV · 8–96 kHz · 0.1–10 seconds. Each line covers one model window and may overlap.")
    Text("Model · ${capability.sampleRate} Hz · ${capability.windowSamples} samples per window")
    SpeechChoice("Language", capability.languages, language, "Package default", idle) { language = it }
    SpeechChoice("Mode", capability.modes, mode, "Default · ${capability.defaultMode}", idle) { mode = it }
    FilterChip(timing, { timing = !timing }, { Text("Request timestamps") }, enabled = idle)
    Button({ run(null) }, enabled = idle) { Text("Transcribe bundled WAV") }
    OutlinedButton({ picker.launch(arrayOf("audio/wav", "audio/x-wav")) }, enabled = idle) { Text("Choose WAV") }
    val seconds = "%.1f".format(capability.windowSamples.toDouble() / capability.sampleRate)
    Text("Microphone · first result after $seconds s of audio or when you finish. Only recent captions are kept.")
    if (active == null) {
        OutlinedButton({ permission.launch(android.Manifest.permission.RECORD_AUDIO) }, enabled = idle) {
            Text("Start package microphone")
        }
    } else {
        finish?.let { signal ->
            Button({ signal.complete(Unit); finish = null }) { Text("Finish captions") }
        }
    }
    captions?.let { Text(it) }
}
