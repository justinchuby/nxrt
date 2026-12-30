package ai.nxrt.playground

import ai.nxrt.Session
import ai.nxrt.Tensor

internal class Binding(val key: String, val port: String, val dtype: Int, val shape: LongArray) {
    fun checked(value: Tensor?, symbols: MutableMap<Long, Long>): Tensor {
        require(value != null && value.dtype == dtype && value.shape.size == shape.size) {
            "Expected $port with type $dtype and rank ${shape.size}. Check the catalog revision."
        }
        for ((i, dim) in shape.withIndex()) {
            val actual = value.shape[i]
            val expected = if (dim < 0) symbols.getOrPut(dim) { actual } else dim
            require(actual >= 0 && actual == expected) {
                "Unexpected shape ${value.shape.contentToString()} for $port. Check the input and catalog revision."
            }
        }
        return value
    }
}

/** A signed catalog stage compiled from an application-input tensor workflow. */
internal class CatalogCall(val artifact: String, private val inputs: List<Binding>, private val outputs: List<Binding>) {
    val inputPorts = inputs.associate { it.key to it.port }
    val outputPorts = outputs.associate { it.key to it.port }
    val carries = inputPorts.keys.intersect(outputPorts.keys)

    fun initialState() = inputs.filter { it.key in carries }.associateTo(mutableMapOf()) { item ->
        val shape = item.shape.map { it.coerceAtLeast(0) }.toLongArray()
        val width = when (item.dtype) { 7 -> 8; 1 -> 4; else -> 1 }
        val bytes = shape.fold(width) { n, d -> Math.multiplyExact(n, d.toInt()) }
        item.key to Tensor(item.dtype, shape, ByteArray(bytes))
    }

    fun run(session: Session, values: Map<String, Tensor>, selecting: Set<String>? = null): Map<String, Tensor> {
        require(values.size == inputs.size &&
            (selecting == null || selecting.isNotEmpty() && outputPorts.keys.containsAll(selecting))) {
            "Check the input and output names for $artifact."
        }
        val symbols = mutableMapOf<Long, Long>()
        val feeds = inputs.associate { it.port to it.checked(values[it.key], symbols) }
        val requested = outputs.filter { selecting == null || it.key in selecting }
        val result = session.run(feeds, requested.map { it.port })
        return requested.associate { it.key to it.checked(result[it.port], symbols) }
    }
}
