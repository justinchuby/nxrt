package ai.nxrt.playground

import ai.nxrt.Model
import android.util.Half
import ai.nxrt.ModelSignature
import ai.nxrt.TensorPayload
import ai.nxrt.tensorPayload
import ai.nxrt.ModelPort
import ai.nxrt.Tensor
import java.nio.ByteBuffer
import java.nio.ByteOrder

private const val editorLimit = 1_000_000L

internal enum class EditorType(val dtype: Int, private val width: Int) {
    Float32(1, 4), UInt8(2, 1), Int8(3, 1), UInt16(4, 2), Int16(5, 2), Int32(6, 4), Int64(7, 8),
    Bool(9, 1), Float16(10, 2), Float64(11, 8), UInt32(12, 4), UInt64(13, 8), BFloat16(16, 2);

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
                Float16 -> {
                    val half = Half.toHalf(value.toFloatOrNull() ?: invalid())
                    if (!Half.toFloat(half).isFinite()) invalid()
                    bytes.putShort(half)
                }
                BFloat16 -> {
                    val bits = value.toFloatOrNull()?.takeIf { it.isFinite() }?.toRawBits() ?: invalid()
                    // Keep the upper half of binary32, rounding ties to even.
                    val upper = (bits + 0x7fff + ((bits ushr 16) and 1)) ushr 16
                    if (upper and 0x7f80 == 0x7f80) invalid()
                    bytes.putShort(upper.toShort())
                }
                Float64 -> bytes.putDouble(value.toDoubleOrNull()?.takeIf { it.isFinite() } ?: invalid())
                UInt16 -> bytes.putShort(value.toUShortOrNull()?.toShort() ?: invalid())
                Int16 -> bytes.putShort(value.toShortOrNull() ?: invalid())
                UInt32 -> bytes.putInt(value.toUIntOrNull()?.toInt() ?: invalid())
                UInt64 -> bytes.putLong(value.toULongOrNull()?.toLong() ?: invalid())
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
                Float16 -> Half.toFloat(bytes.short).toString()
                BFloat16 -> Float.fromBits(bytes.short.toInt() shl 16).toString()
                Float64 -> bytes.double.toString()
                UInt16 -> bytes.short.toUShort().toString()
                Int16 -> bytes.short.toString()
                UInt32 -> bytes.int.toUInt().toString()
                UInt64 -> bytes.long.toULong().toString()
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

internal sealed class MediaInput(val description: String) {
    data class RGB(val width: Int, val height: Int) :
        MediaInput("Center crop · RGB $width × $height · NHWC UInt8")
    data object ImageNet : MediaInput("Center crop · ImageNet RGB 224 × 224 · NCHW Float32")
    data object Waveform : MediaInput("Mono 16 kHz PCM16 WAV · 0.1–10 s · Float32 [1, samples]")

    companion object {
        fun forPort(port: ModelPort): MediaInput? =
            if (port.hasInitializer == true) null else port.shape?.let { format(port.dtype, it) }

        fun forPort(port: Model.Port): MediaInput? {
            val type = EditorType.entries.firstOrNull { it.name.lowercase() == port.dtype } ?: return null
            return format(type.dtype, port.shape.map { (it as? Model.Dimension.Fixed)?.size ?: -1L })
        }

        private fun format(dtype: Int, axes: List<Long>): MediaInput? {
            if (axes.isEmpty() || (axes[0] >= 0 && axes[0] != 1L)) return null
            fun matches(vararg shape: Long) = axes.size == shape.size &&
                axes.indices.all { axes[it] < 0 || axes[it] == shape[it] }
            return when {
                dtype == 2 && axes.size == 4 && (axes[3] == 3L || axes[3] < 0) -> {
                    val h = if (axes[1] < 0) 224L else axes[1]
                    val w = if (axes[2] < 0) 224L else axes[2]
                    if (h in 1L..4096L && w in 1L..4096L && h * w * 3 <= editorLimit)
                        RGB(w.toInt(), h.toInt()) else null
                }
                dtype == 1 && matches(1, 3, 224, 224) -> ImageNet
                dtype == 1 && axes.size == 2 && (axes[1] < 0 || axes[1] in 1600L..160000L) -> Waveform
                else -> null
            }
        }
    }
}

internal class MediaFeed(port: ModelPort, val tensor: Tensor) {
    val name = port.name
    val sizes = buildMap<Long, String> {
        val axes = port.shape
        val mismatch = "Media shape " + tensor.shape.contentToString() +
            " does not match $name. Choose a matching file or enter values."
        require(port.dtype == tensor.dtype && axes != null && axes.size == tensor.shape.size) { mismatch }
        axes.forEachIndexed { i, axis ->
            val n = tensor.shape[i]
            if (axis < 0) {
                require(getOrPut(axis) { n.toString() } == n.toString()) { mismatch }
            } else require(axis == n) { mismatch }
        }
    }
}

// Source and prepared symbol IDs are independent. Join by port name and
// axis position, then enforce the prepared graph's equality constraints.
internal fun feeds(source: ModelSignature, prepared: ModelSignature, edits: Map<String, String>,
                   dimensions: Map<Long, String>, media: MediaFeed? = null): Map<String, Tensor> {
    var remaining = editorLimit
    val bound = mutableMapOf<Long, Long>()
    val ports = source.inputs.associateBy { it.name }
    require(media == null || prepared.inputs.any { it.name == media.name }) {
        "Prepared graph lacks the selected media input. Remove it or change placement."
    }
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
            require(n != null && n in 0..editorLimit && (n == 0L || count <= remaining / n)) {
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
        if (media != null && media.name == port.name) {
            require(media.tensor.dtype == port.dtype && media.tensor.shape.contentEquals(shape)) {
                "Media no longer matches " + port.name + ". Remove it or restore the input sizes."
            }
            port.name to media.tensor
        } else {
            port.name to Tensor(port.dtype, shape, type.parse(edits[port.name].orEmpty(), count.toInt(), port.name))
        }
    }
}

internal data class EditorPayload(val summary: String, val blocked: Boolean)

internal fun editorPayload(signature: ModelSignature, dimensions: Map<Long, String>): EditorPayload {
    val sizes = editorSymbols(signature).associateWith { id ->
        (dimensions[id] ?: "1").toLongOrNull()?.takeIf { it in 0..editorLimit }
            ?: return EditorPayload("Enter an integer from 0 to 1000000 for size s${-id}.", true)
    }
    return editorPayload(signature.tensorPayload(sizes))
}

internal fun editorPayload(payload: TensorPayload): EditorPayload {
    fun display(bytes: Long?) = bytes?.let { "$it B" } ?: "unknown"
    val estimate = "Estimated tensors · inputs ${display(payload.inputBytes)} · outputs ${display(payload.outputBytes)}"
    var remaining = editorLimit
    val blocked = payload.inputs.any { port ->
        val count = port.elements ?: return@any port.unknown == TensorPayload.Unknown.Overflow
        if (count > remaining) return@any true
        remaining -= count
        false
    }
    return EditorPayload(estimate + if (blocked) "\nReduce input sizes to at most one million elements total or use the SDK."
        else "\nDense data only. Peak memory unknown.", blocked)
}

// Named dimensions share a single value across inputs. Anonymous dimensions
// remain independent even when their labels resemble a named dimension.
internal class WorkflowForm(val ports: Model.TensorPorts) {
    data class Axis(val name: String, val index: Int? = null) {
        val label get() = if (index == null) name else "$name[$index]"
    }

    private fun axis(name: String, i: Int, dim: Model.Dimension) = when (dim) {
        is Model.Dimension.Symbol -> Axis(dim.name)
        Model.Dimension.Any -> Axis(name, i)
        is Model.Dimension.Fixed -> null
    }

    val axes = ports.inputs.toSortedMap().flatMap { (name, port) ->
        port.shape.mapIndexedNotNull { i, dim -> axis(name, i, dim) }
    }.distinct()

    fun label(name: String, port: Model.Port): String {
        val shape = port.shape.mapIndexed { i, dim ->
            if (dim is Model.Dimension.Fixed) dim.size.toString() else checkNotNull(axis(name, i, dim)).label
        }
        return "$name · ${port.dtype} $shape" + if (port.required == false) " · optional" else ""
    }

    fun bindings(media: Map<String, Tensor>): Map<Axis, String> {
        val sizes = mutableMapOf<Axis, String>()
        var remaining = editorLimit
        for ((name, tensor) in media.toSortedMap()) {
            val mismatch = "Media shape ${tensor.shape.contentToString()} conflicts with $name or a shared dimension. Choose another file or remove media."
            val port = ports.inputs[name]
            require(port != null && port.shape.size == tensor.shape.size &&
                EditorType.from(tensor.dtype)?.name?.lowercase() == port.dtype) { mismatch }
            var count = 1L
            port.shape.forEachIndexed { i, dim ->
                val n = tensor.shape[i]
                require(n > 0 && count <= remaining / n) {
                    "Use positive dimensions and at most one million attached elements in total."
                }
                count *= n
                val key = axis(name, i, dim)
                if (key == null) require(dim == Model.Dimension.Fixed(n)) { mismatch }
                else require(sizes.getOrPut(key) { n.toString() } == n.toString()) { mismatch }
            }
            remaining -= count
        }
        return sizes
    }

    private data class Input(val name: String, val type: EditorType, val shape: LongArray, val count: Int)

    private fun plan(edits: Map<String, String>, sizes: Map<Axis, String>, media: Map<String, Tensor>): List<Input> {
        var remaining = editorLimit
        val result = mutableListOf<Input>()
        for ((name, port) in ports.inputs.toSortedMap()) {
            val text = edits[name].orEmpty()
            val attached = media[name]
            if (attached == null && port.required == false && text.isBlank()) continue
            val type = EditorType.entries.firstOrNull { it.name.lowercase() == port.dtype }
                ?: throw IllegalArgumentException("The editor cannot supply $name as ${port.dtype}. Choose another workflow or use the SDK.")
            var count = 1L
            val shape = LongArray(port.shape.size) { i ->
                val dim = port.shape[i]
                val n = if (dim is Model.Dimension.Fixed) dim.size
                    else (sizes[checkNotNull(axis(name, i, dim))] ?: "1").toLongOrNull()
                require(n != null && n in 0..editorLimit && (n == 0L || count <= editorLimit / n)) {
                    "Check $name axis $i. Use nonnegative sizes up to one million elements."
                }
                count *= n
                n
            }
            require(count <= remaining) { "Reduce workflow inputs to one million elements in total." }
            remaining -= count
            if (attached != null) {
                require(attached.shape.contentEquals(shape) && attached.dtype == type.dtype) {
                    "Sizes changed for $name. Restore the attached shape or remove media."
                }
            }
            result += Input(name, type, shape, count.toInt())
        }
        return result
    }

    fun payload(edits: Map<String, String>, sizes: Map<Axis, String>, media: Map<String, Tensor>,
                outputs: List<String>): TensorPayload {
        val inputs = plan(edits, sizes, media)
        val symbols = mutableMapOf<String, Long>()
        for (input in inputs) {
            ports.inputs.getValue(input.name).shape.forEachIndexed { i, dim ->
                if (dim is Model.Dimension.Symbol) symbols[dim.name] = input.shape[i]
            }
        }
        // Output-only extents have no binding. Never apply the editor's input default to them.
        val selected = outputs.map { name ->
            val port = requireNotNull(ports.outputs[name]) { "Choose an output declared by this workflow." }
            val shape = LongArray(port.shape.size) { i ->
                when (val dim = port.shape[i]) {
                    is Model.Dimension.Fixed -> dim.size
                    is Model.Dimension.Symbol -> symbols[dim.name] ?: -1L
                    Model.Dimension.Any -> -1L
                }
            }
            val type = EditorType.entries.firstOrNull { it.name.lowercase() == port.dtype }
            ModelPort(name, type?.dtype ?: 0, shape)
        }
        val feeds = inputs.map { ModelPort(it.name, it.type.dtype, it.shape) }
        return ModelSignature(feeds, selected).tensorPayload()
    }

    fun feeds(edits: Map<String, String>, sizes: Map<Axis, String>, media: Map<String, Tensor> = emptyMap()): Map<String, Tensor> {
        return plan(edits, sizes, media).associate { (name, type, shape, count) ->
            name to (media[name] ?: Tensor(type.dtype, shape, type.parse(edits[name].orEmpty(), count, name)))
        }
    }
}
