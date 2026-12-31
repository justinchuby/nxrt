package ai.nxrt

import java.io.Closeable

/** Feed contiguous mono samples in order. Drafts replace earlier audio
 * with the same start. End includes any trimmed silence. */
class Utterances(policy: ByteArray, sampleRate: Int, maxSamples: Int) : Closeable {
    data class Event(val audio: FloatArray, val start: Long, val endExclusive: Long, val final: Boolean)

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

    fun finish(): Event? = read(null)

    @Synchronized private fun read(samples: FloatArray?): Event? {
        check(handle != 0L) { "Open a new utterance stream after close." }
        val audio = UtteranceNative.push(handle, samples, info) ?: return null
        return Event(audio, info[0], info[1], info[2] != 0L)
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
