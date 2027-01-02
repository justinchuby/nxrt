package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.Tensor
import ai.nxrt.resampledPCM
import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.SystemClock
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*

internal const val captureRate = 16000
internal data class SpeechWindow(val samples: FloatArray, val final: Boolean)

// The clip CTC contract has no cache ports. Each draft replaces the previous transcript.
// Conflate snapshots, never PCM chunks. A slow consumer still sees the entire utterance.
internal fun Flow<FloatArray>.speechWindows(target: Int, maxSamples: Int) = flow {
    require(target in 8000..192000 && maxSamples in (target + 9) / 10..target * 10) { "Invalid CTC sample limit." }
    val samples = FloatArray(maxSamples)
    var count = 0
    this@speechWindows.takeWhile { pcm ->
        var start = 0
        while (start < pcm.size && count < maxSamples) {
            val n = minOf(pcm.size - start, target - count % target, maxSamples - count)
            pcm.copyInto(samples, count, start, start + n)
            count += n
            start += n
            if (count % target == 0 && count < maxSamples) emit(SpeechWindow(samples.copyOf(count), false))
        }
        count < maxSamples
    }.collect()
    require(count >= (target + 9) / 10) { "Speak for at least 0.1 seconds before finishing." }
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
    val minimum = AudioRecord.getMinBufferSize(captureRate, channel, encoding)
    check(minimum > 0) { "16 kHz recording unavailable. Choose a WAV instead." }
    val recorder = AudioRecord(MediaRecorder.AudioSource.MIC, captureRate, channel, encoding, maxOf(minimum, 32000))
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

private suspend fun Context.sampleStream(finish: Deferred<Unit>, source: CTCSource): Flow<FloatArray> {
    val pcm = waveform(null).toFloatArray()
    source.checkClip((pcm.size.toLong() * source.rate + captureRate / 2) / captureRate)
    return flow {
        for (start in pcm.indices step 1600) {
            if (finish.isCompleted) break
            val end = minOf(start + 1600, pcm.size)
            delay((end - start) * 1000L / captureRate)
            emit(pcm.copyOfRange(start, end))
        }
    }
}

internal suspend fun Context.streamSpeech(source: CTCSource, host: ConcurrencyLimiter, sample: Boolean,
                                          finish: Deferred<Unit>, ready: () -> Unit,
                                          update: (String, Int, Boolean) -> Unit) {
    val path = withContext(Dispatchers.IO) { source.open() }
    withRecognizer(source, path, host) { recognizer ->
        currentCoroutineContext().ensureActive()
        val blocks = if (sample) {
            val audio = sampleStream(finish, source)
            withContext(Dispatchers.Main.immediate) { ready() }
            audio
        } else microphone(finish, ready, ::captureBlocks)
        val windows = blocks.resampledPCM(captureRate, source.rate).speechWindows(source.rate, source.maxSamples)
        windows.flowOn(Dispatchers.IO).conflate().collect { window ->
            currentCoroutineContext().ensureActive()
            val count = window.samples.size
            val pcm = Tensor.floats(longArrayOf(1, count.toLong()), window.samples)
            val text = recognizer.transcribe(pcm, source.rate)
            withContext(Dispatchers.Main.immediate) { update(text, count, window.final) }
        }
    }
}
