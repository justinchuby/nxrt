package ai.nxrt

import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Dense tensor bytes are little endian. dtype is the ONNX TensorProto.DataType code. */
class Tensor(val dtype: Int, val shape: LongArray, val data: ByteArray) {
    companion object {
        private fun checkCount(shape: LongArray, count: Int) {
            require(shape.all { it >= 0 }) {
                "Use concrete nonnegative tensor dimensions. Received ${shape.contentToString()}."
            }
            if (count == 0 && 0L in shape) return
            // Divide the supplied count to avoid overflowing a shape product.
            var remaining = count.toLong()
            for (dim in shape) {
                if (dim == 0L || remaining % dim != 0L) {
                    remaining = 0
                    break
                }
                remaining /= dim
            }
            require(remaining == 1L) {
                "Tensor shape ${shape.contentToString()} does not match $count elements. Check the dimensions."
            }
        }

        private fun storage(shape: LongArray, count: Int, width: Int): ByteBuffer {
            checkCount(shape, count)
            require(count <= Int.MAX_VALUE / width) { "Tensor exceeds JVM array limits. Use fewer elements." }
            return ByteBuffer.allocate(count * width).order(ByteOrder.LITTLE_ENDIAN)
        }

        fun floats(shape: LongArray, values: FloatArray): Tensor {
            val data = storage(shape, values.size, 4)
            data.asFloatBuffer().put(values)
            return Tensor(1, shape, data.array())
        }

        fun ints(shape: LongArray, values: IntArray): Tensor {
            val data = storage(shape, values.size, 4)
            data.asIntBuffer().put(values)
            return Tensor(6, shape, data.array())
        }

        fun longs(shape: LongArray, values: LongArray): Tensor {
            val data = storage(shape, values.size, 8)
            data.asLongBuffer().put(values)
            return Tensor(7, shape, data.array())
        }
    }

    private fun view(type: Int, width: Int, name: String): ByteBuffer {
        require(dtype == type && data.size % width == 0) {
            "Expected $name bytes, got dtype=$dtype and ${data.size} bytes"
        }
        checkCount(shape, data.size / width)
        return ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
    }

    fun toFloatArray(): FloatArray {
        val view = view(1, 4, "FLOAT").asFloatBuffer()
        return FloatArray(view.remaining()).also { view.get(it) }
    }

    fun toIntArray(): IntArray {
        val view = view(6, 4, "INT32").asIntBuffer()
        return IntArray(view.remaining()).also { view.get(it) }
    }

    fun toLongArray(): LongArray {
        val view = view(7, 8, "INT64").asLongBuffer()
        return LongArray(view.remaining()).also { view.get(it) }
    }
}

/** Preserves the native error code and the full UTF-8 cause. */
class NxrtException internal constructor(val code: Int, detail: ByteArray) :
    RuntimeException(detail.decodeToString())

internal fun String.utf8(field: String): ByteArray {
    require(isNotEmpty() && '\u0000' !in this) { "$field must be nonempty and contain no NUL" }
    return encodeToByteArray(throwOnInvalidSequence = true)
}

/** Source or prepared graph facts. dtype is the ONNX tensor type or 0 if unknown.
 * A null shape denotes unknown rank or a non-tensor. An empty list denotes a scalar.
 * Equal negative extents denote one symbol within this session. Bind concrete values before run.
 */
class ModelPort internal constructor(utf8: ByteArray, val dtype: Int, dimensions: LongArray?, initializer: Int = -1) {
    /** Describe a logical tensor for payload estimation. Negative extents are symbol IDs. */
    constructor(name: String, dtype: Int, shape: LongArray?) : this(name.encodeToByteArray(), dtype, shape)

    /** Only reported by inspect. Session ports describe the prepared graph. */
    val hasInitializer: Boolean? = if (initializer < 0) null else initializer != 0
    val name = utf8.decodeToString()
    val shape = dimensions?.toList()
}

data class ModelSignature(val inputs: List<ModelPort>, val outputs: List<ModelPort>)

/** Source declarations only. No kernels, weights or memory fit have been verified. */
class ModelDeclaration internal constructor(
    val irVersion: Long, val defaultOpset: Long, val externalInitializerTensors: Long,
    inputs: Array<ModelPort>, outputs: Array<ModelPort>
) {
    val signature = ModelSignature(inputs.toList(), outputs.toList())

    /** Keep initializers at their defaults for automatic feeds on this same immutable model. */
    fun usingDefaults(prepared: ModelSignature): ModelSignature {
        val initialized = signature.inputs.filter { it.hasInitializer == true }.map { it.name }.toSet()
        return prepared.copy(inputs = prepared.inputs.filterNot { it.name in initialized })
    }
}

/** Bounded session aggregates. No graph names, paths or input data. */
class SessionDiagnostics internal constructor(
    deviceName: ByteArray, val mixedPlacement: Boolean, val fallback: Boolean,
    val loadNanoseconds: Long, val successfulRuns: Long, val totalRunNanoseconds: Long,
    lastRun: Long, val cacheHits: Long, val cacheMisses: Long, val prebindHits: Long,
    activationBytes: Long
) {
    val device = deviceName.decodeToString()
    val lastRunNanoseconds = lastRun.takeIf { it >= 0 }
    /** Most recent complete activation plan. Process memory is not measured. */
    val plannedActivationBytes = activationBytes.takeIf { it >= 0 }
}

/** Request targets, not a list of installed providers. */
enum class ExecutionDevice(internal val wire: String) {
    CPU("cpu"), COREML("coreml"), MLX("mlx"), WEBGPU("webgpu"), QNN("qnn")
}

sealed class PlacementPolicy(val device: ExecutionDevice?) {
    internal val target: String? get() = if (this === RequireDriftGles) "ml_drift:opengl_es" else device?.wire
    object Automatic : PlacementPolicy(null)
    /** Requires the app's Drift GLES libraries. Host I/O, exclusive plugin ownership. */
    object RequireDriftGles : PlacementPolicy(null)
    class Prefer(device: ExecutionDevice) : PlacementPolicy(device)
    class Require(device: ExecutionDevice) : PlacementPolicy(device)
}

/** Prepared provider assignment. The planning device does not prove kernel execution. */
class ExecutionRegion internal constructor(
    providerName: ByteArray, deviceName: ByteArray, val deviceIndex: Long, nodes: Long
) {
    val provider = providerName.decodeToString()
    val device = deviceName.decodeToString()
    /** Unavailable when the executor has no source cover. */
    val sourceNodes = nodes.takeIf { it >= 0 }
}

/** Prepared graph placement. Region and transfer counts need a partition plan. */
class SessionPlacement internal constructor(
    name: ByteArray, val deviceIndex: Long, val mixed: Boolean, regionCount: Long,
    transferCount: Long, reason: ByteArray
) {
    val device = name.decodeToString()
    val regions = regionCount.takeIf { it >= 0 }
    val transfers = transferCount.takeIf { it >= 0 }
    /** For local display only. Provider errors may include private paths. */
    val fallbackReason = reason.takeIf { it.isNotEmpty() }?.decodeToString()
}

/** Evidence from one prepared session. No feeds or inference required.
 * Keep local, since provider diagnostics can contain private paths.
 */
class PreparationReport internal constructor(
    val runtimeVersion: String, val requestedPlacement: PlacementPolicy,
    val signature: ModelSignature, val placement: SessionPlacement,
    /** Bounded preview in partition order. Use executionRegion for the full list. */
    val regions: List<ExecutionRegion>,
    /** Null when diagnostics were disabled at load. Captured without running the model. */
    val loadNanoseconds: Long?
) {
    val omittedRegions = (placement.regions ?: 1L) - regions.size
    /** Unknown rank, type or at least one unbound dimension. Scalars are concrete. */
    val unresolvedInputs = signature.inputs.filter { port ->
        port.dtype == 0 || port.shape == null || port.shape.any { it < 0 }
    }

    val routeSummary: String get() = buildString {
        append(if (placement.mixed) "Mixed devices" else "Device · ${placement.device}:${placement.deviceIndex}")
        for (region in regions) {
            append("\nProvider · ${region.provider} · ${region.device}:${region.deviceIndex}")
            region.sourceNodes?.let { append(" · $it source nodes") }
        }
        if (omittedRegions > 0) append("\n$omittedRegions more regions")
        placement.transfers?.let { append("\nPlanned transfers · $it") }
        placement.fallbackReason?.let { append("\nCPU fallback · $it") }
    }

    val summary: String get() {
        val status = if (placement.fallbackReason == null) "Placement prepared" else "Partial · CPU fallback"
        val next = if (unresolvedInputs.isEmpty()) "Run with representative inputs."
            else "Resolve input types or shapes (${unresolvedInputs.size}) before running."
        val load = loadNanoseconds?.let { "\nNative load · $it ns" }.orEmpty()
        return "$status · NXRT $runtimeVersion\n$routeSummary$load\nExecution and peak memory unverified. $next"
    }
}

/** Open, run and close on one worker thread. Use Kotlin's use {} to release the model. */
class Session private constructor(path: String, diagnostics: Boolean, limit: Long, placement: PlacementPolicy,
                                  admission: ConcurrencyLimiter?) : Closeable {
    private val diagnosticsEnabled = diagnostics
    val requestedPlacement = placement
    private val owner = Thread.currentThread()
    private var handle = admission.withGrant { host ->
        sessionNative.open(path.utf8("Model path"), diagnostics, limit, placement.target?.encodeToByteArray(),
            placement is PlacementPolicy.Prefer, host)
    }

    companion object {
        val runtimeVersion: String get() = sessionNative.version().decodeToString()

        /** Read an immutable local ONNX source on a worker without opening a session.
         * Zero IR or default opset indicates missing or ambiguous version information.
         * Only root dense and sparse initializer tensors count towards externalInitializerTensors.
         */
        fun inspect(path: String, maxLoadBytes: Long? = null): ModelDeclaration {
            require(maxLoadBytes == null || maxLoadBytes > 0) { "Use a positive byte limit or omit maxLoadBytes" }
            return sessionNative.inspect(path.utf8("Model path"), maxLoadBytes ?: 0)
        }

        /** Limits source, expanded graph and inline tensors independently.
         * External mappings and execution memory are separate.
         */
        fun open(path: String, diagnostics: Boolean = false, maxLoadBytes: Long? = null,
                 placement: PlacementPolicy = PlacementPolicy.Automatic, admission: ConcurrencyLimiter? = null): Session {
            require(maxLoadBytes == null || maxLoadBytes > 0) {
                "Use a positive byte limit or omit maxLoadBytes for loader defaults."
            }
            return Session(path, diagnostics, maxLoadBytes ?: 0, placement, admission)
        }
    }

    private fun checkOwner() {
        check(Thread.currentThread() === owner) {
            "Run and close this session on its original worker thread ${owner.name}"
        }
    }

    /** Actual prepared graph placement, available without timing. */
    fun placement(): SessionPlacement {
        checkOwner()
        check(handle != 0L) { "Session is closed. Read placement before closing." }
        return sessionNative.placement(handle)
    }

    /** Read in plan order. Use index zero when placement().regions is null. */
    fun executionRegion(index: Long): ExecutionRegion {
        checkOwner()
        check(handle != 0L) { "Session is closed. Read regions before closing." }
        require(index >= 0) { "Use a nonnegative region index." }
        return sessionNative.region(handle, index)
    }

    /** Read the plan without enabling diagnostics or allocating input tensors. */
    fun preparationReport(): PreparationReport {
        val plan = placement()
        val preview = List(minOf(plan.regions ?: 1L, 8L).toInt()) { executionRegion(it.toLong()) }
        return PreparationReport(runtimeVersion, requestedPlacement, signature(), plan, preview,
            if (diagnosticsEnabled) diagnostics().loadNanoseconds else null)
    }

    /** Collect activation estimates for subsequent eligible runs on this session.
     * Requires diagnostics at open. Use a separate session for timing.
     * Returns false for a partitioned session without a whole-graph estimate.
     */
    fun enableActivationMemoryPlan(): Boolean {
        checkOwner()
        check(handle != 0L) { "Enable activation planning before closing the session." }
        return sessionNative.enableActivationMemoryPlan(handle)
    }

    /** Requires opt-in at open. The snapshot survives close. */
    fun diagnostics(): SessionDiagnostics {
        checkOwner()
        check(handle != 0L) { "Session is closed. Read diagnostics before closing." }
        return sessionNative.diagnostics(handle)
    }

    /** Copies names and shapes. No inference is performed. */
    fun signature(): ModelSignature {
        checkOwner()
        check(handle != 0L) { "Session is closed. Open a new session before inspecting ports." }
        return ModelSignature(sessionNative.ports(handle, false).toList(), sessionNative.ports(handle, true).toList())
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
        return names.zip(sessionNative.run(handle, inputNames, tensors, outputNames)).toMap()
    }

    override fun close() {
        checkOwner()
        if (handle != 0L) {
            sessionNative.close(handle)
            handle = 0L
        }
    }
}

private val sessionNative get() = nativeBinding(Native)

private object Native {

    external fun version(): ByteArray
    external fun inspect(path: ByteArray, limit: Long): ModelDeclaration
    external fun open(path: ByteArray, diagnostics: Boolean, limit: Long, device: ByteArray?, fallback: Boolean, host: Long): Long
    external fun region(session: Long, index: Long): ExecutionRegion
    external fun placement(session: Long): SessionPlacement
    external fun enableActivationMemoryPlan(session: Long): Boolean
    external fun diagnostics(session: Long): SessionDiagnostics
    external fun ports(session: Long, output: Boolean): Array<ModelPort>
    external fun run(
        session: Long,
        names: Array<ByteArray>,
        values: Array<Tensor>,
        outputs: Array<ByteArray>
    ): Array<Tensor>
    external fun close(session: Long)
}
