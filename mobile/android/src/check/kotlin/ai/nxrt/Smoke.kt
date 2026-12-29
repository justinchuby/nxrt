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
