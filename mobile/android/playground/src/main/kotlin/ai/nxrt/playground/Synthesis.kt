package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.HubArtifact
import ai.nxrt.Tensor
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
import org.json.JSONObject

private const val rate = 16_000
private const val sample = "Welcome to the playground."

internal class Synthesis(context: Context) {
    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 120_000_000)
    val model = context.pin("mms.json")
    val vocab = context.pin("mms_vocab.json")

    suspend fun render(root: File, host: HostAdmission, text: String): ShortArray = withContext(Dispatchers.IO) {
        val table = JSONObject(vocab.open(root).readText())
        val ids = voiceIds(text) { table.getLong(it.toString()) }
        val shape = longArrayOf(1, ids.size.toLong())
        val inputs = mapOf("input_ids" to Tensor.longs(shape, ids),
            "attention_mask" to Tensor.longs(shape, LongArray(ids.size) { 1L }))
        ensureActive()
        val output = Stage.open("mms", model.open(root).absolutePath, maxLoadBytes = 128_000_000, admission = host, execution = Stage.Execution.PRIVATE_NODES).use {
            it.run(inputs, listOf("waveform")).getValue("waveform")
        }
        ensureActive()
        voicePcm(output)
    }
}

internal fun voiceIds(text: String, lookup: (Char) -> Long): LongArray {
    require(text.length <= 100 && text.any { it in 'a'..'z' || it in 'A'..'Z' } &&
        text.all { it in 'a'..'z' || it in 'A'..'Z' || it in " '-.,?!\n" }) {
        "Enter up to 100 English characters. Spell out numbers and use basic punctuation."
    }
    val phrase = text.lowercase().split(Regex("[ .,?!\\n]+")).filter { it.isNotEmpty() }.joinToString(" ")
    // The pinned VITS export interleaves blank ID zero, including both ends.
    val ids = LongArray(phrase.length * 2 + 1)
    phrase.forEachIndexed { i, c -> ids[i * 2 + 1] = lookup(c) }
    return ids
}

internal fun voicePcm(output: Tensor): ShortArray {
    val samples = output.toFloatArray()
    require(output.shape.contentEquals(longArrayOf(1, samples.size.toLong())) &&
        samples.size in 1..30 * rate && samples.all { it.isFinite() } && samples.any { kotlin.math.abs(it) > .001f }) {
        "Expected up to 30 seconds of audible mono speech. Try a shorter English sentence."
    }
    return ShortArray(samples.size) { (samples[it].coerceIn(-1f, 1f) * 32767).toInt().toShort() }
}

// Keep PCM in memory. Losing focus or unplugging headphones ends playback.
private suspend fun Context.playSpeech(samples: ShortArray) {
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

@Composable
internal fun SynthesisLab(voice: Synthesis, root: File, lifecycle: Lifecycle, idle: Boolean,
                          start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    val context = LocalContext.current.applicationContext
    var text by remember { mutableStateOf(sample) }
    var pcm by remember { mutableStateOf<ShortArray?>(null) }
    var playback by remember { mutableStateOf<Job?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) playback?.cancel()
            if (event == Lifecycle.Event.ON_STOP) { pcm = null; text = sample }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); playback?.cancel() }
    }
    Text("Text to speech · MMS English · CPU", style = MaterialTheme.typography.titleMedium)
    OutlinedTextField(text, { text = it; pcm = null }, enabled = idle, label = { Text("English sentence") })
    Text("Up to 100 characters · Noncommercial use only", style = MaterialTheme.typography.bodySmall)
    Button({
        val input = text
        start {
            pcm = null
            val result = voice.render(root, host, input)
            if (input == text && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) pcm = result
        }
    }, enabled = idle) { Text("Synthesize speech") }
    pcm?.let { audio ->
        Text("Speech ready · ${audio.size * 1000L / rate} ms · 16 kHz mono")
        if (playback != null) {
            Button({ playback?.cancel() }) { Text("Stop playback") }
        } else {
            OutlinedButton({ start {
                playback = currentCoroutineContext().job
                try { context.playSpeech(audio) } finally { playback = null }
            } }, enabled = idle) { Text("Play speech") }
        }
    }
}
