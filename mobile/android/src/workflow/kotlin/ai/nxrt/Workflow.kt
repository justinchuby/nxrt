package ai.nxrt

import java.io.Closeable

/** One CPU sequence. Open, run, reset and close on the same worker thread. */
class Workflow private constructor(private var handle: Long) : Closeable {
    private val owner = Thread.currentThread()

    companion object {
        /** Feedback starts matching logical application inputs at zero with empty symbolic axes. */
        fun open(path: String, entry: String? = null, capacity: Int? = null, feedback: Boolean = false,
                 maxLoadBytes: Long? = null, admission: ConcurrencyLimiter? = null): Workflow {
            require((capacity == null || capacity > 0) && (maxLoadBytes == null || maxLoadBytes > 0))
            return Workflow(admission.withGrant { host ->
                nativeBinding(WorkflowNative).open(path.utf8("Workflow path"), entry?.utf8("Entrypoint"),
                    capacity ?: 0, feedback, maxLoadBytes ?: 0, host)
            })
        }
    }

    private fun live(): Long {
        check(owner === Thread.currentThread() && handle != 0L) { "Use a live workflow on its owning worker." }
        return handle
    }

    fun run(inputs: Map<String, Tensor>, outputs: List<String>): Map<String, Tensor> {
        val pairs = inputs.toList()
        val names = outputs.toList()
        require(names.isNotEmpty() && names.distinct().size == names.size)
        val result = WorkflowNative.run(live(), Array(pairs.size) { pairs[it].first.utf8("Input name") },
            Array(pairs.size) { pairs[it].second }, Array(names.size) { names[it].utf8("Output name") })
        return names.zip(result).toMap()
    }

    fun reset() = WorkflowNative.reset(live())

    data class Info(val vocabulary: Int, val stop: Boolean, val feedbackBytes: Long)

    fun info(token: Long = -1): Info {
        val fields = WorkflowNative.info(live(), token)
        return Info(fields[0].toInt(), fields[1] != 0L, fields[2])
    }

    override fun close() {
        if (handle != 0L) {
            WorkflowNative.close(live())
            handle = 0
        }
    }
}

private object WorkflowNative {
    external fun open(path: ByteArray, entry: ByteArray?, capacity: Int, feedback: Boolean, limit: Long, host: Long): Long
    external fun run(handle: Long, names: Array<ByteArray>, values: Array<Tensor>, outputs: Array<ByteArray>): Array<Tensor>
    external fun reset(handle: Long)
    external fun info(handle: Long, token: Long): LongArray
    external fun close(handle: Long)
}
