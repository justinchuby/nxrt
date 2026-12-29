package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import java.io.File
import java.util.concurrent.Executors
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*

private const val rate = 16000
internal data class SpeechWindow(val samples: FloatArray, val final: Boolean)

// This export has no cache ports. Each draft replaces the previous transcript.
// Conflate snapshots, never PCM chunks. A slow consumer still sees the entire utterance.
internal fun speechWindows(read: suspend (FloatArray, Int, Int) -> Int) = flow {
    val samples = FloatArray(rate * 10)
    var count = 0
    while (count < samples.size) {
        currentCoroutineContext().ensureActive()
        val requested = minOf(1600, rate - count % rate)
        val received = read(samples, count, requested)
        require(received in 0..requested) { "Invalid audio block." }
        if (received == 0) break
        count += received
        if (count % rate == 0 && count < samples.size) emit(SpeechWindow(samples.copyOf(count), false))
    }
    require(count >= 1600) { "Speak for at least 0.1 seconds before finishing." }
    emit(SpeechWindow(samples.copyOf(count), true))
}

internal fun <T> Context.microphone(finish: Deferred<Unit>, ready: () -> Unit,
    windows: (suspend (FloatArray, Int, Int) -> Int) -> Flow<T>
) = flow {
    currentCoroutineContext().ensureActive()
    check(checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
        "Allow microphone access in Settings or choose a WAV."
    }
    val channel = AudioFormat.CHANNEL_IN_MONO
    val encoding = AudioFormat.ENCODING_PCM_16BIT
    val minimum = AudioRecord.getMinBufferSize(rate, channel, encoding)
    check(minimum > 0) { "16 kHz recording unavailable. Choose a WAV instead." }
    val recorder = AudioRecord(MediaRecorder.AudioSource.MIC, rate, channel, encoding, maxOf(minimum, 32000))
    try {
        check(recorder.state == AudioRecord.STATE_INITIALIZED) { "Microphone unavailable. Choose a WAV instead." }
        recorder.startRecording()
        check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Cannot start microphone." }
        withContext(Dispatchers.Main.immediate) { ready() }
        val block = ShortArray(1600)
        var deadline = SystemClock.elapsedRealtime() + 3000
        emitAll(windows read@{ samples, offset, size ->
            while (!finish.isCompleted) {
                currentCoroutineContext().ensureActive()
                check(SystemClock.elapsedRealtime() < deadline) { "Microphone timed out. Check audio input and retry." }
                val n = recorder.read(block, 0, size, AudioRecord.READ_NON_BLOCKING)
                check(n >= 0) { "Microphone interrupted. Check audio input and retry." }
                if (n > 0) {
                    for (i in 0 until n) samples[offset + i] = block[i] / 32768f
                    deadline = SystemClock.elapsedRealtime() + 3000
                    return@read n
                }
                delay(20)
            }
            0
        })
    } finally {
        recorder.release()
    }
}

private suspend fun Context.sampleStream(finish: Deferred<Unit>): Flow<SpeechWindow> {
    val pcm = waveform(null).toFloatArray()
    return speechWindows { samples, offset, size ->
        val n = minOf(size, pcm.size - offset)
        if (n == 0 || finish.isCompleted) return@speechWindows 0
        delay(n * 1000L / rate)
        pcm.copyInto(samples, offset, offset, offset + n)
        n
    }
}

internal suspend fun Context.streamSpeech(pin: HubArtifact, root: File, host: HostAdmission, sample: Boolean,
                                          finish: Deferred<Unit>, ready: () -> Unit,
                                          update: (String, Int, Boolean) -> Unit) {
    // Kotlin Session requires open, run and close on the same worker.
    Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
        withContext(worker) {
            val path = pin.open(root)
            val tokens = speechTokens()
            withFeatures(host) { features ->
                Session.open(path.absolutePath, maxLoadBytes = 30_000_000, admission = host).use { recognizer ->
                    ensureActive()
                    val source = if (sample) {
                        val audio = sampleStream(finish)
                        withContext(Dispatchers.Main.immediate) { ready() }
                        audio
                    } else microphone(finish, ready, ::speechWindows)
                    source.flowOn(Dispatchers.IO).conflate().collect { window ->
                        ensureActive()
                        val count = window.samples.size
                        val pcm = Tensor.floats(longArrayOf(1, count.toLong()), window.samples)
                        val inputs = features.run(mapOf("pcm" to pcm), listOf("audio_signal", "length"))
                        ensureActive()
                        val logits = recognizer.run(inputs, listOf("logprobs")).getValue("logprobs")
                        val text = decodeSpeech(logits, tokens)
                        withContext(Dispatchers.Main.immediate) { update(text, count, window.final) }
                    }
                }
            }
        }
    }
}
