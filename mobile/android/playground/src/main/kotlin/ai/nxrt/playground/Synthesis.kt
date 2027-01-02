package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubArtifact
import ai.nxrt.Tensor
import ai.nxrt.Model
import ai.nxrt.ModelStore
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import kotlinx.coroutines.*

internal class SpeechClip(val samples: ShortArray, val rate: Int)
private const val sample = "Welcome to the playground."

internal class Synthesis(private val model: HubArtifact, private val vocab: HubArtifact) {

    private suspend fun <T> withVoice(root: File, host: ConcurrencyLimiter,
                                      body: suspend (Model, Model.Descriptor) -> T): T = withContext(Dispatchers.IO) {
        ensureActive()
        Stage.withModel("mms", model.open(root), maxLoadBytes = 128_000_000,
            admission = host, sidecar = vocab.open(root) to "vocab.json") { owner ->
            val voice = checkNotNull(owner.descriptors.singleOrNull { it.synthesis != null }) {
                "Expected one speech synthesis interface in the example."
            }
            body(owner, voice)
        }
    }

    suspend fun inspect(root: File, host: ConcurrencyLimiter) =
        ModelStore.withLease(root) { withVoice(root, host) { _, voice -> checkNotNull(voice.synthesis) } }

    suspend fun render(root: File, host: ConcurrencyLimiter, text: String) =
        withVoice(root, host) { owner, voice -> owner.speechClip(text, voice.entry) }
}

private suspend fun Model.speechClip(text: String, entry: String?): SpeechClip {
    currentCoroutineContext().ensureActive()
    val audio = prepareSynthesis(entry).synthesize(text)
    currentCoroutineContext().ensureActive()
    return SpeechClip(voicePcm(audio.samples, audio.sampleRate), audio.sampleRate)
}

@Composable
internal fun ExampleVoiceLab(voice: Synthesis, root: File, host: ConcurrencyLimiter, lifecycle: Lifecycle,
                             idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    var capability by remember(root, voice) { mutableStateOf<Model.SynthesisCapability?>(null) }
    var error by remember(root, voice) { mutableStateOf<String?>(null) }
    var attempt by remember(root, voice) { mutableIntStateOf(0) }
    LaunchedEffect(root, voice, attempt) {
        error = null
        try {
            capability = voice.inspect(root, host)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            error = e.message ?: "Cannot inspect voice."
        }
    }
    Text("MMS English · Noncommercial use only", style = MaterialTheme.typography.bodySmall)
    val inspected = capability
    if (inspected != null) {
        SynthesisLab(inspected, lifecycle, idle, { voice.render(root, host, it) }, initial = sample, start = start)
    } else if (error != null) {
        Text(error.orEmpty())
        TextButton({ attempt++ }, enabled = idle) { Text("Retry voice inspection") }
    } else Text("Checking voice…")
}

internal fun voicePcm(output: Tensor, rate: Int): ShortArray {
    val samples = output.toFloatArray()
    require(rate in 8000..192000 && output.shape.contentEquals(longArrayOf(1, samples.size.toLong())) &&
        samples.all { it.isFinite() }) { "Expected finite mono audio at 8–192 kHz. Check the voice package." }
    require(samples.size <= 30 * rate) { "Speech exceeds 30 seconds. Try a shorter sentence." }
    require(samples.any { kotlin.math.abs(it) > .001f }) {
        "The voice returned silent audio. Try synthesizing again or change the text."
    }
    return ShortArray(samples.size) { (samples[it].coerceIn(-1f, 1f) * 32767).toInt().toShort() }
}

// Keep PCM in memory. Losing focus or unplugging headphones ends playback.
private suspend fun Context.playSpeech(samples: ShortArray, rate: Int) {
    val manager = getSystemService(AudioManager::class.java)
    val attributes = AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()
    val job = currentCoroutineContext().job
    val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
        .setAudioAttributes(attributes).setOnAudioFocusChangeListener { if (it < 0) job.cancel() }.build()
    val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) { job.cancel() }
    }
    check(manager.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
        "Audio is busy. Finish other playback and try again."
    }
    try {
        ContextCompat.registerReceiver(this, unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY),
            ContextCompat.RECEIVER_NOT_EXPORTED)
        try {
            withContext(Dispatchers.IO) {
                val track = AudioTrack.Builder().setAudioAttributes(attributes)
                    .setAudioFormat(AudioFormat.Builder().setSampleRate(rate).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                    .setBufferSizeInBytes(samples.size * 2).setTransferMode(AudioTrack.MODE_STATIC).build()
                try {
                    check(track.write(samples, 0, samples.size) == samples.size) {
                        "Could not buffer the speech. Try a shorter sentence."
                    }
                    ensureActive()
                    track.play()
                    val done = withTimeoutOrNull(samples.size * 1000L / rate + 3000L) {
                        while (track.playbackHeadPosition < samples.size) delay(40)
                        true
                    }
                    check(done == true) { "Audio playback stalled. Check the output device and retry." }
                } finally {
                    track.release()
                }
            }
        } finally {
            unregisterReceiver(unplugged)
        }
    } finally {
        manager.abandonAudioFocusRequest(focus)
    }
}

internal suspend fun synthesizePackage(text: String, open: () -> File, entry: String?, limit: Long,
                                       host: ConcurrencyLimiter): SpeechClip = withContext(Dispatchers.IO) {
    Model.withInspected(open().absolutePath, limit, host) { owner ->
        owner.speechClip(text, entry)
    }
}

@Composable
internal fun SynthesisLab(capability: Model.SynthesisCapability, lifecycle: Lifecycle, idle: Boolean,
                          render: suspend (String) -> SpeechClip, initial: String = "",
                          start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    var text by remember { mutableStateOf(initial) }
    var pcm by remember { mutableStateOf<SpeechClip?>(null) }
    var playback by remember { mutableStateOf<Job?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) playback?.cancel()
            if (event == Lifecycle.Event.ON_STOP) { pcm = null; text = initial }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); playback?.cancel() }
    }
    OutlinedTextField(text, { text = it; pcm = null }, Modifier.testTag("synthesisInput"), enabled = idle,
        label = { Text("Text to speak") })
    InsertText("speech input", text, idle) { text = it; pcm = null }
    val bytes = text.toByteArray().size
    Text("$bytes / ${capability.maxUtf8Bytes} UTF-8 bytes · ${capability.sampleRate} Hz")
    var show by remember { mutableStateOf(false) }
    TextButton({ show = !show }) { Text("Supported characters") }
    if (show) {
        Text(capability.alphabet)
        Text("Separators · " + org.json.JSONObject.quote(capability.separators))
        if (capability.lowercaseAscii) Text("ASCII letters are converted to lowercase.")
    }
    Button({
        val input = text
        start {
            pcm = null
            val result = render(input)
            if (input == text && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) pcm = result
        }
    }, enabled = idle && bytes > 0 && bytes <= capability.maxUtf8Bytes) { Text("Synthesize speech") }
    pcm?.let { audio ->
        val clock = if (audio.rate % 1000 == 0) "${audio.rate / 1000} kHz" else "${audio.rate} Hz"
        Text("Speech ready · ${audio.samples.size * 1000L / audio.rate} ms · $clock mono")
        if (playback != null) {
            Button({ playback?.cancel() }) { Text("Stop playback") }
        } else {
            OutlinedButton({ start {
                playback = currentCoroutineContext().job
                try { context.playSpeech(audio.samples, audio.rate) } finally { playback = null }
            } }, enabled = idle) { Text("Play speech") }
        }
    }
}
