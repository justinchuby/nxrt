package ai.nxrt.playground

import ai.nxrt.ModelSignature
import ai.nxrt.Tensor
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal enum class EditorType(val dtype: Int, private val width: Int) {
    Float32(1, 4), UInt8(2, 1), Int8(3, 1), Int32(6, 4), Int64(7, 8), Bool(9, 1);

    companion object {
        fun from(dtype: Int) = entries.firstOrNull { it.dtype == dtype }
    }

    fun parse(text: String, count: Int, port: String): ByteArray {
        val bytes = ByteBuffer.allocate(count * width).order(ByteOrder.LITTLE_ENDIAN)
        if (text.isBlank()) return bytes.array()
        fun invalid(): Nothing = error("Enter valid $name values for $port.")
        for (part in text.splitToSequence(',')) {
            require(bytes.hasRemaining()) { "Enter $count values for $port." }
            val value = part.trim()
            when (this) {
                Float32 -> bytes.putFloat(value.toFloatOrNull()?.takeIf { it.isFinite() } ?: invalid())
                UInt8 -> bytes.put(value.toUByteOrNull()?.toByte() ?: invalid())
                Int8 -> bytes.put(value.toByteOrNull() ?: invalid())
                Int32 -> bytes.putInt(value.toIntOrNull() ?: invalid())
                Int64 -> bytes.putLong(value.toLongOrNull() ?: invalid())
                Bool -> bytes.put(when (value) {
                    "true", "1" -> 1
                    "false", "0" -> 0
                    else -> error("Enter true, false, 1 or 0 for $port.")
                }.toByte())
            }
        }
        require(!bytes.hasRemaining()) { "Enter $count values for $port." }
        return bytes.array()
    }

    fun preview(data: ByteArray): String {
        val bytes = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        return List(minOf(data.size / width, 8)) {
            when (this) {
                Float32 -> bytes.float.toString()
                UInt8 -> bytes.get().toUByte().toString()
                Int8 -> bytes.get().toString()
                Int32 -> bytes.int.toString()
                Int64 -> bytes.long.toString()
                Bool -> (bytes.get().toInt() != 0).toString()
            }
        }.joinToString()
    }
}

internal fun editorSymbols(signature: ModelSignature) = signature.inputs
    .filter { it.hasInitializer != true }.flatMap { it.shape.orEmpty() }
    .filter { it < 0 }.distinct().sortedDescending()

// Source and prepared symbol IDs are independent. Join by port name and
// axis position, then enforce the prepared graph's equality constraints.
internal fun feeds(source: ModelSignature, prepared: ModelSignature, edits: Map<String, String>,
                   dimensions: Map<Long, String>): Map<String, Tensor> {
    var remaining = 1_000_000L
    val bound = mutableMapOf<Long, Long>()
    val ports = source.inputs.associateBy { it.name }
    return prepared.inputs.associate { port ->
        val type = EditorType.from(port.dtype)
        val declared = ports[port.name]
        val axes = declared?.shape
        val plan = port.shape
        require(type != null && declared?.dtype == port.dtype && axes != null && plan != null && axes.size == plan.size) {
            "Unsupported type or rank for ${port.name}. Check placement or use the SDK."
        }
        var count = 1L
        val shape = LongArray(axes.size) { index ->
            val dim = axes[index]
            val n = if (dim < 0) (dimensions[dim] ?: "1").toLongOrNull() else dim
            require(n != null && n in 0..1_000_000L && (n == 0L || count <= remaining / n)) {
                "Use nonnegative sizes and at most one million input elements total."
            }
            val expected = plan[index]
            require(n == if (expected < 0) bound.getOrPut(expected) { n } else expected) {
                "Size for ${port.name} conflicts with the prepared graph."
            }
            count *= n
            n
        }
        require(count <= remaining) { "Too many input values. Choose a smaller graph." }
        remaining -= count
        port.name to Tensor(port.dtype, shape, type.parse(edits[port.name].orEmpty(), count.toInt(), port.name))
    }
}
