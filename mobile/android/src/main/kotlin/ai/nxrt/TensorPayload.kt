package ai.nxrt

/** Logical dense ONNX payloads. These are not allocation sizes or a peak memory bound. */
class TensorPayload internal constructor(val inputs: List<Port>, val outputs: List<Port>) {
    enum class Unknown { Rank, Dimension, ElementType, Overflow }
    data class Port(val name: String, val elements: Long?, val bytes: Long?, val unknown: Unknown?)

    private fun total(ports: List<Port>, field: (Port) -> Long?): Long? {
        var sum = 0L
        for (port in ports) {
            val value = field(port) ?: return null
            if (value > Long.MAX_VALUE - sum) return null
            sum += value
        }
        return sum
    }

    val inputBytes: Long? get() = total(inputs, Port::bytes)
    val outputBytes: Long? get() = total(outputs, Port::bytes)
    val inputElements: Long? get() = total(inputs, Port::elements)
}

private fun ModelPort.measure(sizes: Map<Long, Long>): TensorPayload.Port {
    fun unknown(reason: TensorPayload.Unknown, count: Long? = null) = TensorPayload.Port(name, count, null, reason)
    val axes = shape?.map { if (it < 0) sizes[it] ?: -1L else it } ?: return unknown(TensorPayload.Unknown.Rank)
    var count = 1L
    if (0L in axes) {
        count = 0L
    } else {
        if (-1L in axes) return unknown(TensorPayload.Unknown.Dimension)
        for (n in axes) {
            if (count > Long.MAX_VALUE / n) return unknown(TensorPayload.Unknown.Overflow)
            count *= n
        }
    }
    // Bytes per complete packing group, followed by a rounded partial group.
    val (group, width) = when (dtype) {
        1, 6, 12 -> 1L to 4L
        2, 3, 9, in 17..20, 24 -> 1L to 1L
        4, 5, 10, 16 -> 1L to 2L
        7, 11, 13, 14 -> 1L to 8L
        15 -> 1L to 16L
        in 21..23 -> 2L to 1L
        25, 26 -> 4L to 1L
        27, 28 -> 4L to 3L
        else -> return unknown(TensorPayload.Unknown.ElementType, count)
    }
    val tail = ((count % group) * width + group - 1) / group
    if (count / group > (Long.MAX_VALUE - tail) / width) return unknown(TensorPayload.Unknown.Overflow, count)
    return TensorPayload.Port(name, count, count / group * width + tail, null)
}

/** Bind negative IDs from this signature only. Omitted symbols stay unresolved.
 * Source inputs with default initializers are excluded unless explicitly requested. */
fun ModelSignature.tensorPayload(sizes: Map<Long, Long> = emptyMap(), includeInitializers: Boolean = false): TensorPayload {
    val symbols = (inputs + outputs).flatMap { it.shape.orEmpty() }.filter { it < 0 }.toSet()
    for ((id, size) in sizes) {
        require(id in symbols && size >= 0) {
            "Invalid size $size for symbol $id. Use this signature's negative IDs and nonnegative extents."
        }
    }
    return TensorPayload(inputs.filter { includeInitializers || it.hasInitializer != true }.map { it.measure(sizes) },
        outputs.map { it.measure(sizes) })
}

/** Logical bytes of selected inputs under two explicit shape bindings.
 * Each tensor is packed independently. This excludes allocator and provider overhead. */
class InputPayloadChange internal constructor(val before: TensorPayload, val after: TensorPayload) {
    /** Signed difference. A missing total on either side leaves the change unknown. */
    val deltaBytes: Long? get() {
        val first = before.inputBytes ?: return null
        val last = after.inputBytes ?: return null
        return last - first
    }
}

/** Compare the same named feeds without counting unrelated inputs or outputs.
 * Selecting an initializer explicitly includes it. No tensor storage is allocated. */
fun ModelSignature.inputPayloadChange(
    names: Set<String>, from: Map<Long, Long>, to: Map<Long, Long>
): InputPayloadChange {
    require(names.isNotEmpty()) { "Select at least one input to compare." }
    val selected = inputs.filter { it.name in names }
    val missing = (names - selected.map { it.name }.toSet()).minOrNull()
    require(missing == null) { "Unknown input '$missing'. Select names from this model signature." }
    val feeds = ModelSignature(selected, emptyList())
    return InputPayloadChange(feeds.tensorPayload(from, includeInitializers = true),
        feeds.tensorPayload(to, includeInitializers = true))
}
