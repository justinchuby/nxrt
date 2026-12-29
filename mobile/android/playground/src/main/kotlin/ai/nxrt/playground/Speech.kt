package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import android.media.AudioFormat
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.*

private const val formatHelp = "Choose a mono 16 kHz PCM16 WAV recording from 0.1 to 10 seconds."

private suspend fun Context.waveform(uri: Uri?): Tensor {
    val extractor = MediaExtractor()
    try {
        val source = if (uri == null) assets.openFd("brother.wav")
            else requireNotNull(contentResolver.openAssetFileDescriptor(uri, "r")) { formatHelp }
        source.use { extractor.setDataSource(it) }
        require(extractor.trackCount == 1) { formatHelp }
        val format = extractor.getTrackFormat(0)
        require(format.getString(MediaFormat.KEY_MIME) == MediaFormat.MIMETYPE_AUDIO_RAW &&
            format.getInteger(MediaFormat.KEY_CHANNEL_COUNT) == 1 &&
            format.getInteger(MediaFormat.KEY_SAMPLE_RATE) == 16000 &&
            format.containsKey(MediaFormat.KEY_PCM_ENCODING) &&
            format.getInteger(MediaFormat.KEY_PCM_ENCODING) == AudioFormat.ENCODING_PCM_16BIT) { formatHelp }
        extractor.selectTrack(0)
        val pcm = ByteBuffer.allocate(320000).order(ByteOrder.LITTLE_ENDIAN)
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
        require(size in 3200..320000 && size % 2 == 0) { formatHelp }
        pcm.flip()
        pcm.limit(size)
        val samples = FloatArray(size / 2) { pcm.short / 32768f }
        return Tensor.floats(longArrayOf(1, samples.size.toLong()), samples)
    } finally {
        extractor.release()
    }
}

private suspend fun Context.transcribe(uri: Uri?, pin: HubArtifact, root: File, host: ai.nxrt.HostAdmission): String {
    val signal = waveform(uri)
    val model = pin.open(root)
    val graph = File.createTempFile("features", ".onnx.textproto", cacheDir)
    val features = try {
        assets.open("nemo_features.onnx.textproto").use { input ->
            graph.outputStream().use { input.copyTo(it) }
        }
        Session.open(graph.absolutePath, maxLoadBytes = 30_000_000, admission = host).use {
            it.run(mapOf("pcm" to signal), listOf("audio_signal", "length"))
        }
    } finally {
        graph.delete()
    }
    currentCoroutineContext().ensureActive()
    val logits = Session.open(model.absolutePath, maxLoadBytes = 30_000_000, admission = host).use {
        it.run(features, listOf("logprobs")).getValue("logprobs")
    }
    val tokens = assets.open("nemo_tokens.txt").bufferedReader().use { reader ->
        reader.readLines().map { it.substringBeforeLast(' ') }
    }
    require(tokens.size == 1025 && tokens.last() == "<blk>" &&
        logits.shape.size == 3 && logits.shape[0] == 1L && logits.shape[2] == tokens.size.toLong()) {
        "Expected NeMo English CTC scores and matching token list."
    }
    val values = logits.toFloatArray()
    require(values.size % tokens.size == 0 && values.all { it.isFinite() }) { "Invalid CTC scores." }
    var previous = tokens.lastIndex
    return buildString {
        for (offset in values.indices step tokens.size) {
            val best = tokens.indices.maxBy { values[offset + it] }
            if (best != previous && best != tokens.lastIndex) append(tokens[best])
            previous = best
        }
    }.replace('▁', ' ').trim()
}

@Composable
internal fun SpeechLab(pin: HubArtifact, root: File, lifecycle: Lifecycle, idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    var text by remember { mutableStateOf<String?>(null) }
    var credits by remember { mutableStateOf(false) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) text = null }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val host = LocalAdmission.current
    fun predict(uri: Uri?) {
        start {
            text = null
            text = withContext(Dispatchers.IO) { context.transcribe(uri, pin, root, host) }
        }
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) predict(uri)
    }
    Text("English transcription · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Mono 16 kHz PCM16 WAV · 0.1–10 seconds. Recordings stay on this device.")
    Button({ predict(null) }, enabled = idle) { Text("Transcribe sample") }
    OutlinedButton({ picker.launch(arrayOf("audio/*")) }, enabled = idle) { Text("Choose WAV") }
    text?.let { Text(it.ifEmpty { "No speech detected" }) }
    TextButton({ credits = !credits }) { Text("Credits") }
    if (credits) {
        Text(remember { context.assets.open("Speech-Credits.txt").bufferedReader().use { it.readText() } })
    }
}
