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

    @Test fun environmentHints() {
        assertEquals("emulator", environmentHint("ranchu", "test"))
        assertEquals("emulator", environmentHint("other", "sdk_gphone64_arm64"))
        assertEquals("unknown", environmentHint("other", "test"))
    }

    @Test fun compareOutputs() {
        fun value(x: Float) = Tensor.floats(longArrayOf(1), floatArrayOf(x))
        assertTrue(CpuReference.matches(value(1.00005f), value(1f)))
        assertFalse(CpuReference.matches(value(1.001f), value(1f)))
        assertFalse(CpuReference.matches(value(Float.NaN), value(Float.NaN)))
        assertFalse(CpuReference.matches(value(1f), Tensor.floats(longArrayOf(), floatArrayOf(1f))))
        assertFalse(CpuReference.matches(Tensor(2, longArrayOf(1), byteArrayOf(1)), Tensor(2, longArrayOf(1), byteArrayOf(0))))
    }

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

    @Test fun quotaReservationsAndDeletion() = runBlocking {
        val directory = File(context.cacheDir, UUID.randomUUID().toString())
        val root = File(directory, "ModelLab-${UUID.randomUUID()}")
        val other = File(directory, "ModelLab-${UUID.randomUUID()}")
        check(root.mkdirs())
        try {
            File(root, "local.onnx").writeText("abc")
            File(root, "title").writeText("metadata")
            ModelFiles.setLimit(directory, 8)
            assertEquals(ModelFiles.Budget(3, 8), ModelFiles.budget(directory))
            val admitted = CompletableDeferred<Unit>()
            val writer = launch {
                ModelFiles.reserving(root, 5) {
                    File(root, "weights.bin").writeText("ab")
                    admitted.complete(Unit)
                    awaitCancellation()
                }
            }
            withTimeout(5000) { admitted.await() }
            assertEquals(8L, ModelFiles.budget(directory).charged)
            try {
                ModelFiles.reserving(other, 1) { fail("Overcommit") }
                fail("Missing quota error")
            } catch (_: IllegalStateException) {}
            writer.cancelAndJoin()
            assertEquals(5L, ModelFiles.budget(directory).charged)
            ModelFiles.withLease(root) {
                ModelFiles.remove(root)
                assertEquals(5L, ModelFiles.budget(directory).charged)
                assertThrows(IllegalStateException::class.java) { ModelFiles.setLimit(directory, 4) }
            }
            ModelFiles.reserving(other, 8) {}
            ModelFiles.setLimit(directory, null)
            assertEquals(ModelFiles.Budget(0, null), ModelFiles.budget(directory))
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
