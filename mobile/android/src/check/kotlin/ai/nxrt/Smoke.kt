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
    }
    Session.open(path, diagnostics = true, placement = prefer).use {
        val plan = it.placement()
        check(plan.device == "cpu" && plan.deviceIndex == 0L && !plan.mixed)
        check(plan.fallbackReason.orEmpty().contains("Qnn") && it.diagnostics().fallback)
        val x = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
        check(it.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray().last() == 3f)
    }
    Session.open(path).use { plain ->
        failure<NxrtException>("disabled") { plain.diagnostics() }
    }
    failure<IllegalArgumentException>("positive") { Session.open(path, maxLoadBytes = 0) }
    failure<NxrtException>("text_bytes") { Session.open(path, maxLoadBytes = 1) }
    val session = Session.open(path, diagnostics = true, maxLoadBytes = 65536)
    val before = session.diagnostics()
    check(before.lastRunNanoseconds == null && before.successfulRuns == 0L)
    val signature = session.signature()
    val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
    val feeds = mapOf("X" to input)
    val fetches = listOf("Y")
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
    check(signature.inputs.single().name == "X" && signature.inputs.single().shape == listOf(1L, 4L))
    check(signature.outputs.single().name == "Y" && signature.outputs.single().dtype == 1)
    check(result.shape.contentEquals(input.shape))
    check(result.toFloatArray().contentEquals(floatArrayOf(0f, 0f, 2f, 3f)))
}

fun main(args: Array<String>) {
    val model = File(args.single())
    check(model.isFile)
    smoke(model.absolutePath)
    println("NXRT Kotlin/JNI CPU smoke passed")
}
