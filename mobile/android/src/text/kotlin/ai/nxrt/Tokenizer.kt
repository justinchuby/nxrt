package ai.nxrt

import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Local Hugging Face tokenizer. Reuse with use { ... } off the UI thread. */
class Tokenizer(json: ByteArray) : Closeable {
    private var handle = textNative.create(json)
    private fun live() = handle.also { check(it != 0L) { "Tokenizer is closed." } }

    @Synchronized
    fun encode(text: String, addSpecialTokens: Boolean = false): LongArray {
        val bytes = textNative.encode(live(), text.encodeToByteArray(throwOnInvalidSequence = true), addSpecialTokens)
        val ids = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer()
        return LongArray(ids.remaining()).also { ids.get(it) }
    }

    @Synchronized
    fun decode(ids: LongArray, skipSpecialTokens: Boolean = false): String =
        textNative.decode(live(), ids, skipSpecialTokens).decodeToString(throwOnInvalidSequence = true)

    @Synchronized
    override fun close() {
        if (handle != 0L) {
            textNative.release(handle)
            handle = 0
        }
    }
}

private val textNative get() = nativeBinding(TextNative)

private object TextNative {
    external fun create(json: ByteArray): Long
    external fun encode(tokenizer: Long, text: ByteArray, addSpecial: Boolean): ByteArray
    external fun decode(tokenizer: Long, ids: LongArray, skipSpecial: Boolean): ByteArray
    external fun release(tokenizer: Long)
}
