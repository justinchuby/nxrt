package ai.nxrt.playground

import ai.nxrt.Session
import ai.nxrt.Tensor
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import kotlinx.coroutines.*
import org.junit.Assert.*
import org.junit.Test

class ModelFilesTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun removalDrainsReaders() = runBlocking {
        val directory = File(context.cacheDir, UUID.randomUUID().toString())
        val root = File(directory, "ModelLab-${UUID.randomUUID()}")
        check(root.mkdirs())
        try {
            val model = File(root, "relu.onnx.textproto")
            context.assets.open(model.name).use { src -> model.outputStream().use { src.copyTo(it) } }
            ModelFiles.withLease(root) {
                ModelFiles.withLease(root) {
                    ModelFiles.remove(root)
                    assertTrue(ModelFiles.roots(directory).isEmpty())
                    try {
                        ModelFiles.withLease(root) { fail("Admitted a new reader") }
                        fail("Missing removal error")
                    } catch (_: IllegalStateException) {}
                }
                Session.open(model.absolutePath).use { session ->
                    val x = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
                    val y = session.run(mapOf("X" to x), listOf("Y")).getValue("Y")
                    assertArrayEquals(floatArrayOf(0f, 0f, 2f, 3f), y.toFloatArray(), 0f)
                }
            }
            assertTrue(directory.list()!!.isEmpty())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test fun cancellationAndRecovery() = runBlocking {
        val directory = File(context.cacheDir, UUID.randomUUID().toString())
        val root = File(directory, "ModelLab")
        check(root.mkdirs())
        try {
            val admitted = CompletableDeferred<Unit>()
            val reader = launch {
                ModelFiles.withLease(root) {
                    admitted.complete(Unit)
                    awaitCancellation()
                }
            }
            withTimeout(5000) { admitted.await() }
            ModelFiles.remove(root)
            assertTrue(root.isDirectory)
            reader.cancelAndJoin()
            assertFalse(root.exists())
            check(root.mkdir())
            check(File(directory, ".delete-ModelLab").createNewFile())
            assertTrue(ModelFiles.roots(directory).isEmpty())
            assertTrue(directory.list()!!.isEmpty())
        } finally {
            directory.deleteRecursively()
        }
    }
}
