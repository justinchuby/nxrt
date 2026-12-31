package ai.nxrt

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class SpeechCapability(
    val sampleRate: Int,
    val windowSamples: Int,
    val overlapSamples: Int,
    val languages: List<String>,
    val modes: List<String>,
    val defaultMode: String
)

data class SpeechOptions(
    val sampleRate: Int,
    val maxWindowSamples: Int,
    val origin: Long = 0,
    val language: String? = null,
    val mode: String? = null,
    val timing: Boolean = false,
    val resample: Boolean = false,
    val queueItems: Int = 2,
    val inputBytes: Int = 1024 * 1024,
    val outputBytes: Int = 1024 * 1024
)

data class CaptionWindow(
    val transcript: String,
    val contextStart: Long,
    val coverageStart: Long,
    val endExclusive: Long,
    val sampleRate: Int,
    val stop: Stop,
    val units: List<Unit>?
) {
    enum class Stop { END, NO_SPEECH, LENGTH }
    data class Unit(val text: String, val start: Long, val endExclusive: Long)
}

data class SpeechMetrics(
    val input: Queue,
    val output: Queue,
    val firstPublicationNs: Long?,
    val cancellationToOutcomeNs: Long?
) {
    data class Queue(val peakItems: Long, val peakBytes: Long, val accepted: Long, val blockedAttempts: Long)
}

/** Collect on the model's owning worker. Each collection opens a fresh run.
 * Source samples must be contiguous normalized mono PCM. Transcripts include
 * the whole context, which can overlap the preceding window.
 */
class SpeechModel internal constructor(private val live: () -> Long) {
    fun captions(
        source: Flow<FloatArray>, options: SpeechOptions,
        onMetrics: ((SpeechMetrics) -> Unit)? = null
    ): Flow<CaptionWindow> = flow {
        val run = with(options) {
            require(origin >= 0 && sampleRate > 0 && maxWindowSamples > 0 &&
                queueItems > 0 && inputBytes > 0 && outputBytes > 0) {
                "Choose a nonnegative origin and positive sample rate and speech limits."
            }
            SpeechNative.start(live(), origin, sampleRate, language?.utf8("Language"), mode?.utf8("Mode"),
                timing, resample, maxWindowSamples, queueItems, inputBytes, outputBytes)
        }
        try {
            coroutineScope {
                // Wake both native waits even if either coroutine is blocked in JNI.
                val cancellation = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
                    try { awaitCancellation() } finally { SpeechNative.cancel(run) }
                }
                val producer = launch(Dispatchers.IO) {
                    var position = options.origin
                    try {
                        source.collect { pcm ->
                            val end = Math.addExact(position, pcm.size.toLong())
                            if (!SpeechNative.send(run, position, pcm)) throw InputClosed()
                            position = end
                        }
                        SpeechNative.finish(run)
                    } catch (_: InputClosed) {
                        // The reader owns the terminal result.
                    } catch (error: Throwable) {
                        SpeechNative.cancel(run)
                        throw error
                    }
                }
                try {
                    while (true) {
                        val caption = withContext(Dispatchers.IO) { readCaption(run) } ?: break
                        emit(caption)
                    }
                } finally {
                    SpeechNative.cancel(run)
                    producer.cancel()
                    cancellation.cancel()
                }
            }
        } finally {
            // Keep the return to the collector non-cancellable too. A dispatcher
            // change back to a cancelled Job would discard the settled snapshot.
            withContext(NonCancellable) {
                val m = withContext(Dispatchers.IO) { SpeechNative.close(run, onMetrics != null) }
                if (m != null) onMetrics?.invoke(SpeechMetrics(
                    SpeechMetrics.Queue(m[0], m[1], m[2], m[3]),
                    SpeechMetrics.Queue(m[4], m[5], m[6], m[7]),
                    m[8].takeIf { it >= 0 }, m[9].takeIf { it >= 0 }
                ))
            }
        }
    }

    private class InputClosed : Exception()

    private fun readCaption(run: Long): CaptionWindow? {
        val lease = SpeechNative.next(run)
        if (lease == 0L) return null
        if (lease == -1L) throw CancellationException("Speech recognition cancelled")
        try {
            val info = SpeechNative.info(lease)
            val units = if (info[5] < 0) null else List(info[5].toInt()) { index ->
                val range = LongArray(2)
                val bytes = SpeechNative.text(lease, index, range)
                CaptionWindow.Unit(bytes.decodeToString(), range[0], range[1])
            }
            return CaptionWindow(SpeechNative.text(lease, -1, null).decodeToString(),
                info[0], info[1], info[2], info[3].toInt(), CaptionWindow.Stop.entries[info[4].toInt() - 1], units)
        } finally {
            SpeechNative.release(lease)
        }
    }
}

internal object SpeechNative {
    external fun prepare(model: Long)
    external fun start(model: Long, origin: Long, rate: Int, language: ByteArray?, mode: ByteArray?,
        timing: Boolean, resample: Boolean, samples: Int, items: Int, inputBytes: Int, outputBytes: Int): Long
    external fun send(run: Long, position: Long, samples: FloatArray): Boolean
    external fun finish(run: Long)
    external fun cancel(run: Long)
    external fun next(run: Long): Long
    external fun info(caption: Long): LongArray
    external fun text(caption: Long, index: Int, range: LongArray?): ByteArray
    external fun release(caption: Long)
    external fun close(run: Long, collect: Boolean): LongArray?
}
