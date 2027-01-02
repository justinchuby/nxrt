package ai.nxrt

import java.io.Closeable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** Open a standalone policy or workflow metadata with a paired recognizer.
 * Feed contiguous mono samples in order. Drafts replace earlier audio
 * with the same start. End includes any trimmed silence. */
class Utterances(policy: ByteArray, val sampleRate: Int, private val maxSamples: Int) : Closeable {
    class Event internal constructor(
        val audio: FloatArray, val start: Long, val endExclusive: Long, val final: Boolean,
        val sampleRate: Int, internal val maxSamples: Int
    )

    private val info = LongArray(3)
    private var handle: Long
    val packetLimit: Int

    init {
        val size = IntArray(1)
        handle = nativeBinding(UtteranceNative).open(policy, sampleRate, maxSamples, size)
        packetLimit = size[0]
    }

    fun push(samples: FloatArray): Event? {
        require(samples.size in 1..packetLimit) { "Supply 1 to $packetLimit samples, or call finish." }
        return read(samples)
    }

    /** Split a capture block and await each draft or final before advancing. */
    suspend fun consume(samples: FloatArray, emit: suspend (Event) -> Unit) {
        for (i in samples.indices step packetLimit) {
            currentCoroutineContext().ensureActive()
            val end = i + minOf(packetLimit, samples.size - i)
            val packet = if (samples.size <= packetLimit) samples else samples.copyOfRange(i, end)
            push(packet)?.let { emit(it) }
        }
    }

    fun finish(): Event? = read(null)

    @Synchronized private fun read(samples: FloatArray?): Event? {
        check(handle != 0L) { "Open a new utterance stream after close." }
        val audio = UtteranceNative.push(handle, samples, info) ?: return null
        return Event(audio, info[0], info[1], info[2] != 0L, sampleRate, maxSamples)
    }

    @Synchronized override fun close() {
        UtteranceNative.close(handle)
        handle = 0
    }
}

internal object UtteranceNative {
    external fun open(policy: ByteArray, rate: Int, limit: Int, packet: IntArray): Long
    external fun push(handle: Long, samples: FloatArray?, info: LongArray): FloatArray?
    external fun close(handle: Long)
}
