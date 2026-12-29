package ai.nxrt

import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Dense tensor bytes are little endian. dtype is the ONNX TensorProto.DataType code. */
class Tensor(val dtype: Int, val shape: LongArray, val data: ByteArray) {
    companion object {
        fun floats(shape: LongArray, values: FloatArray): Tensor {
            val data = ByteBuffer.allocate(Math.multiplyExact(values.size, 4))
                .order(ByteOrder.LITTLE_ENDIAN)
            data.asFloatBuffer().put(values)
            return Tensor(1, shape, data.array())
        }
    }

    fun toFloatArray(): FloatArray {
        require(dtype == 1 && data.size % 4 == 0) {
            "Expected FLOAT bytes, got dtype=$dtype and ${data.size} bytes"
        }
        val view = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(view.remaining()).also { view.get(it) }
    }
}

/** Preserves the native error code and the full UTF-8 cause. */
class NxrtException internal constructor(val code: Int, detail: ByteArray) :
    RuntimeException(detail.decodeToString())

private fun String.utf8(field: String): ByteArray {
    require(isNotEmpty() && '\u0000' !in this) { "$field must be nonempty and contain no NUL" }
    return encodeToByteArray(throwOnInvalidSequence = true)
}

/** Prepared graph facts. dtype is the ONNX tensor type or 0 if unknown.
 * A null shape denotes unknown rank or a non-tensor. An empty list denotes a scalar.
 * Equal negative extents denote one symbol within this session. Bind concrete values before run.
 */
class ModelPort internal constructor(utf8: ByteArray, val dtype: Int, dimensions: LongArray?) {
    val name = utf8.decodeToString()
    val shape = dimensions?.toList()
}

data class ModelSignature(val inputs: List<ModelPort>, val outputs: List<ModelPort>)

/** Open, run and close on one worker thread. Use Kotlin's use {} to release the model. */
class Session private constructor(path: String) : Closeable {
    private val owner = Thread.currentThread()
    private var handle = Native.open(path.utf8("Model path"))

    companion object {
        fun open(path: String): Session = Session(path)
    }

    private fun checkOwner() {
        check(Thread.currentThread() === owner) {
            "Run and close this session on its original worker thread ${owner.name}"
        }
    }

    /** Copies names and shapes. No inference is performed. */
    fun signature(): ModelSignature {
        checkOwner()
        check(handle != 0L) { "Session is closed. Open a new session before inspecting ports." }
        return ModelSignature(Native.ports(handle, false).toList(), Native.ports(handle, true).toList())
    }

    /** Synchronous. Do not mutate input arrays during the call. Output tensors own their bytes. */
    fun run(inputs: Map<String, Tensor>, outputs: List<String>): Map<String, Tensor> {
        checkOwner()
        val bindings = inputs.toList()
        val names = outputs.toList()
        require(names.isNotEmpty() && names.distinct().size == names.size) {
            "Request at least one output and give each output name only once"
        }
        val inputNames = Array(bindings.size) { bindings[it].first.utf8("Input name") }
        val tensors = Array(bindings.size) { bindings[it].second }
        val outputNames = Array(names.size) { names[it].utf8("Output name") }
        check(handle != 0L) { "Session is closed. Open a new session before running." }
        return names.zip(Native.run(handle, inputNames, tensors, outputNames)).toMap()
    }

    override fun close() {
        checkOwner()
        if (handle != 0L) {
            Native.close(handle)
            handle = 0L
        }
    }
}

private object Native {
    init { System.loadLibrary("nxrt_jni") }

    external fun open(path: ByteArray): Long
    external fun ports(session: Long, output: Boolean): Array<ModelPort>
    external fun run(
        session: Long,
        names: Array<ByteArray>,
        values: Array<Tensor>,
        outputs: Array<ByteArray>
    ): Array<Tensor>
    external fun close(session: Long)
}
