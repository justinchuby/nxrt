package ai.nxrt

import java.io.File
import java.util.concurrent.FutureTask

private inline fun <reified T : Throwable> failure(message: String, block: () -> Unit): T {
    val cause = runCatching { block() }.exceptionOrNull()
    check(cause is T && cause.message.orEmpty().contains(message)) {
        "Expected ${T::class.java} including '$message', got $cause"
    }
    return cause
}

/** Shared between a JVM using the host C archive and an Android instrumented test. */
fun smoke(path: String) {
    failure<IllegalArgumentException>("NUL") { Session.open("$path\u0000") }
    failure<NxrtException>("missing") { Session.open("$path.missing") }
    failure<NxrtException>("text_bytes") { Session.inspect(path, 1) }
    val source = Session.inspect(path, 65536)
    check(source.irVersion == 11L && source.defaultOpset == 29L && source.externalInitializerTensors == 0L)
    check(source.signature.inputs.single().hasInitializer == false)
    check(source.signature.inputs.single().shape == listOf(1L, 4L))
    check(source.signature.outputs.single().name == "Y")
    val defaultModel = File.createTempFile("default-input", ".onnx.textproto")
    try {
        defaultModel.writeText("""
            ir_version: 11 opset_import { version: 29 }
            graph {
              name: "default"
              input { name: "w" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
              initializer { name: "w" data_type: 1 dims: 1 float_data: 7 }
              node { input: "w" output: "Y" op_type: "Neg" }
              output { name: "Y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
            }
        """.trimIndent())
        val defaults = Session.inspect(defaultModel.absolutePath)
        check(defaults.signature.inputs.single().hasInitializer == true)
        Session.open(defaultModel.absolutePath).use { initialized ->
            check(defaults.usingDefaults(initialized.signature()).inputs.isEmpty())
            check(initialized.run(emptyMap(), listOf("Y")).getValue("Y").toFloatArray().single() == -7f)
        }
    } finally {
        defaultModel.delete()
    }
    val strict = PlacementPolicy.Require(ExecutionDevice.QNN)
    check(failure<NxrtException>("Qnn") { Session.open("$path.missing", placement = strict) }.code == 11)
    val prefer = PlacementPolicy.Prefer(ExecutionDevice.QNN)
    failure<NxrtException>("missing") { Session.open("$path.missing", placement = prefer) }
    Session.open(path, placement = PlacementPolicy.Require(ExecutionDevice.CPU)).use {
        val plan = it.placement()
        check(plan.device == "cpu" && !plan.mixed && plan.fallbackReason == null)
        val evidence = it.preparationReport()
        check(evidence.loadNanoseconds == null && !evidence.summary.contains("Native load"))
        check(evidence.runtimeVersion == Session.runtimeVersion && evidence.unresolvedInputs.isEmpty())
        check(evidence.omittedRegions == 0L && evidence.summary.contains("Execution and peak memory unverified"))
        val region = it.executionRegion(0)
        check(evidence.regions.single().provider == region.provider)
        check(region.provider.isNotBlank() && region.device == "cpu" && region.deviceIndex == 0L)
        check(region.sourceNodes == plan.regions?.let { 1L })
        failure<IllegalArgumentException>("nonnegative") { it.executionRegion(-1) }
        failure<NxrtException>("region index") { it.executionRegion(1) }
    }
    Session.open(path, diagnostics = true, placement = prefer).use {
        val plan = it.placement()
        check(plan.device == "cpu" && plan.deviceIndex == 0L && !plan.mixed)
        val report = it.preparationReport()
        check(report.requestedPlacement === prefer)
        val load = checkNotNull(report.loadNanoseconds)
        check(load == it.diagnostics().loadNanoseconds)
        check(report.summary.contains("Native load · $load ns"))
        check(it.preparationReport().summary.contains("Partial · CPU fallback"))
        check(it.diagnostics().successfulRuns == 0L)
        check(plan.fallbackReason.orEmpty().contains("Qnn") && it.diagnostics().fallback)
        val x = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
        check(it.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray().last() == 3f)
    }
    Session.open(path).use { plain ->
        failure<NxrtException>("disabled") { plain.diagnostics() }
        failure<NxrtException>("diagnostics") { plain.enableActivationMemoryPlan() }
    }
    val measured = Session.open(path, diagnostics = true)
    measured.use {
        check(it.enableActivationMemoryPlan())
        check(it.diagnostics().plannedActivationBytes == null)
        val values = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
        it.run(mapOf("X" to values), listOf("Y"))
        check(it.diagnostics().plannedActivationBytes != null)
    }
    failure<IllegalStateException>("before closing") { measured.enableActivationMemoryPlan() }
    failure<IllegalArgumentException>("positive") { Session.open(path, maxLoadBytes = 0) }
    failure<NxrtException>("text_bytes") { Session.open(path, maxLoadBytes = 1) }
    val session = Session.open(path, diagnostics = true, maxLoadBytes = 65536)
    val before = session.diagnostics()
    check(before.lastRunNanoseconds == null && before.successfulRuns == 0L)
    val signature = session.signature()
    val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
    val feeds = mapOf("X" to input)
    val fetches = listOf("Y")
    ConcurrencyLimiter(0).use { host ->
        failure<NxrtException>("admission denied") { Session.open(path, admission = host) }
        host.setLimit(1)
        Session.open(path, admission = host).use { bound ->
            Thread { host.setLimit(0) }.apply { start(); join() }
            failure<NxrtException>("admission denied") { bound.run(feeds, fetches) }
            check(host.snapshot() == ConcurrencyLimiter.Snapshot(0, 0))
            host.setLimit(1)
            host.close()
            failure<IllegalStateException>("closed") { host.snapshot() }
            check(bound.run(feeds, fetches).getValue("Y").toFloatArray().last() == 3f)
        }
    }
    val result = session.use {
        val task = FutureTask {
            failure<IllegalStateException>("worker thread") { session.close() }
        }
        Thread(task).start()
        task.get()
        val error = failure<NxrtException>("bad🍏") { it.run(feeds, listOf("bad🍏")) }
        check(error.code == 2)
        failure<IllegalArgumentException>("once") { it.run(feeds, listOf("Y", "Y")) }
        failure<NxrtException>("data_len") {
            it.run(mapOf("X" to Tensor(1, input.shape, byteArrayOf(0))), fetches)
        }
        check(it.diagnostics().successfulRuns == 0L)
        val value = it.run(feeds, fetches).getValue("Y")
        it.run(feeds, fetches)
        val snapshot = it.diagnostics()
        check(snapshot.successfulRuns == 2L && snapshot.loadNanoseconds >= 0)
        check(snapshot.totalRunNanoseconds >= checkNotNull(snapshot.lastRunNanoseconds))
        check(!snapshot.fallback && !snapshot.mixedPlacement)
        value
    }
    session.close()
    check(before.device == "cpu")
    failure<IllegalStateException>("closed") { session.diagnostics() }
    failure<IllegalStateException>("closed") { session.run(feeds, fetches) }
    failure<IllegalStateException>("closed") { session.signature() }
    failure<IllegalStateException>("closed") { session.placement() }
    failure<IllegalStateException>("closed") { session.executionRegion(0) }
    check(signature.inputs.single().name == "X" && signature.inputs.single().shape == listOf(1L, 4L))
    check(signature.outputs.single().name == "Y" && signature.outputs.single().dtype == 1)
    check(result.shape.contentEquals(input.shape))
    check(result.toFloatArray().contentEquals(floatArrayOf(0f, 0f, 2f, 3f)))
}

fun packagedGraphsSmoke(cache: File, open: (String) -> java.io.InputStream) {
    for (name in listOf("external.nxrtpackage", "history.nxrtpackage")) {
        val model = File.createTempFile("test", ".nxrtpackage", cache)
        try {
            open(name).use { input -> model.outputStream().use { input.copyTo(it) } }
            if (name == "external.nxrtpackage") packageSmoke(model.absolutePath)
            else {
                val direct = File.createTempFile("history", ".onnx.textproto", cache)
                try {
                    open("history.onnx.textproto").use { input -> direct.outputStream().use { input.copyTo(it) } }
                    historyParity(direct.absolutePath, model.absolutePath)
                } finally {
                    direct.delete()
                }
            }
        } finally {
            model.delete()
        }
    }
}

private fun packageSmoke(path: String) {
    check(Session.inspect(path, 4096).externalInitializerTensors == 1L)
    Session.open(path, maxLoadBytes = 4096).use { session ->
        val x = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
        check(session.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray().single() == 5f)
    }
}

fun main(args: Array<String>) {
    val model = File(args.single())
    check(model.isFile)
    smoke(model.absolutePath)
    historyParity(File(model.parentFile, "history.onnx.textproto").absolutePath,
        File(model.parentFile, "history.nxrtpackage").absolutePath)
    packageSmoke(File(model.parentFile, "external.nxrtpackage").absolutePath)
    accumulatorSmoke(File(model.parentFile, "accumulator.onnx.textproto").absolutePath)
    println("NXRT Kotlin/JNI CPU and state handoff smoke passed")
}

private fun historyParity(direct: String, packaged: String) {
    val baseline = historySmoke(direct)
    for ((source, destination) in listOf(direct to packaged, packaged to direct, packaged to packaged)) {
        val trace = historySmoke(source, destination)
        check(trace.size == baseline.size && trace.indices.all { trace[it].contentEquals(baseline[it]) }) {
            "Direct and packaged KV handoffs differ"
        }
    }
}

fun historySmoke(path: String, destination: String = path): List<ByteArray> {
    val shape = longArrayOf(1, 1, 1, 2)
    val x = mapOf("x" to Tensor.floats(shape, floatArrayOf(2f, 4f)))
    val zero = mapOf("x" to Tensor.floats(shape, floatArrayOf(0f, 0f)))
    val trace = mutableListOf<ByteArray>()
    fun record(result: InvocationResult, a: Float, b: Float) {
        val y = result.tensors.getValue("y")
        check(y.shape.contentEquals(shape) && y.toFloatArray().contentEquals(floatArrayOf(a, b)))
        trace.add(y.data)
    }
    StateOwner.kvCache(2).use { owner ->
        val binding = mapOf("history" to owner)
        val prefix = InvocationSession.open(path, binding).use { first ->
            first.empty("history").use { empty ->
                first.invoke(x, mapOf("history" to empty), listOf("y")).use {
                    record(it, 2f, 4f)
                    it.takeState("next")
                }
            }
        }
        prefix.use {
            val history = mapOf("history" to prefix)
            val thread = FutureTask { runCatching { prefix.close() }.exceptionOrNull() }
            Thread(thread).start()
            check(thread.get() is IllegalStateException)
            StateOwner.kvCache(2).use { other ->
                InvocationSession.open(destination, mapOf("history" to other)).use { foreign ->
                    failure<NxrtException>("") { foreign.invoke(zero, history, listOf("y")).close() }
                }
            }
            InvocationSession.open(destination, binding).use { session ->
                session.invoke(zero, history, listOf("y")).use { branch ->
                    record(branch, 1f, 2f)
                    branch.takeState("next").use { full ->
                        failure<NxrtException>("next") { branch.takeState("next").close() }
                        failure<NxrtException>("") {
                            session.invoke(zero, mapOf("history" to full), listOf("y")).close()
                        }
                    }
                }
                session.empty("history").use { fresh ->
                    session.invoke(zero, mapOf("history" to fresh), listOf("y")).use { record(it, 0f, 0f) }
                }
                session.invoke(x, history, listOf("y")).use { record(it, 2f, 4f) }
            }
            // Evict the denied session, then retry from the same committed prefix.
            ConcurrencyLimiter(1).use { host ->
                repeat(8) { cycle ->
                    val input = if (cycle % 2 == 0) zero else x
                    val reference = if (cycle % 2 == 0) trace[1] else trace[3]
                    InvocationSession.open(destination, binding, admission = host).use { session ->
                        host.setLimit(0)
                        failure<NxrtException>("admission denied") { session.invoke(input, history, listOf("y")).close() }
                    }
                    check(host.snapshot() == ConcurrencyLimiter.Snapshot(0, 0))
                    host.setLimit(1)
                    InvocationSession.open(destination, binding, admission = host).use { replacement ->
                        replacement.invoke(input, history, listOf("y")).use { resumed ->
                            check(resumed.tensors.getValue("y").data.contentEquals(reference))
                            resumed.takeState("next").close()
                        }
                    }
                    check(host.snapshot() == ConcurrencyLimiter.Snapshot(1, 0))
                }
            }
            InvocationSession.open(destination, binding).use { session ->
                prefix.close()
                failure<IllegalStateException>("closed") { session.invoke(x, history, emptyList()).close() }
            }
        }
    }
    return trace
}

fun accumulatorSmoke(path: String) {
    val seed = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
    val delta = mapOf("delta" to Tensor.floats(longArrayOf(1), floatArrayOf(2f)))
    StateOwner.tensorBundle().use { owner ->
        val host = ConcurrencyLimiter(1)
        InvocationSession.open(path, mapOf("prior" to owner), admission = host).use { session ->
            failure<NxrtException>("") { session.initial("prior", mapOf("wrong" to seed)).close() }
            session.initial("prior", mapOf("total" to seed)).use { base ->
                fun step(value: StateValue) = session.invoke(delta, mapOf("prior" to value), listOf("sum"))
                fun sum(result: InvocationResult) = result.tensors.getValue("sum").toFloatArray().single()
                host.use {
                    host.setLimit(0)
                    failure<NxrtException>("admission denied") { step(base).close() }
                    host.setLimit(1)
                }
                step(base).use { check(sum(it) == 5f); it.takeState("next") }.use { next ->
                    step(next).use { check(sum(it) == 7f) }
                }
                step(base).use { check(sum(it) == 5f) }
            }
        }
    }
}
