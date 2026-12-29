package ai.nxrt.playground

import ai.nxrt.ModelStore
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
            ModelStore.withLease(root) {
                ModelStore.withLease(root) {
                    ModelStore.remove(root)
                    assertTrue(ModelStore.roots(directory).isEmpty())
                    try {
                        ModelStore.withLease(root) { fail("Admitted a new reader") }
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

    @Test fun publishAfterQuotaAdmission() = runBlocking {
        val directory = File(context.cacheDir, UUID.randomUUID().toString())
        val stage = File(directory, "staging")
        check(stage.mkdirs())
        try {
            File(stage, "model.onnx").writeText("abc")
            ModelStore.setLimit(directory, 2)
            check(runCatching { ModelStore.publish(stage) }.isFailure)
            check(ModelStore.roots(directory).isEmpty())
            ModelStore.setLimit(directory, 3)
            val root = ModelStore.publish(stage)
            check(ModelStore.roots(directory).single() == root)
            check(runCatching { ModelStore.publish(root) }.isFailure)
            val data = ModelStore.withLease(root) {
                ModelStore.remove(root)
                File(root, "model.onnx").readText()
            }
            assertEquals("abc", data)
            assertEquals(0L, ModelStore.budget(directory).charged)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test fun deletionDrainsWriter() = runBlocking {
        val directory = File(context.cacheDir, UUID.randomUUID().toString())
        val root = ModelStore.destination(directory)
        check(root.mkdirs())
        val alias = File(directory, "alias")
        try {
            java.nio.file.Files.createSymbolicLink(alias.toPath(), directory.toPath())
            val other = File(alias, root.name)
            ModelStore.setLimit(directory, 5)
            val result = ModelStore.reserving(root, 5) {
                val conflict = runCatching { ModelStore.reserving(other, 0) { fail("Duplicate writer") } }
                check(conflict.exceptionOrNull() is IllegalStateException)
                ModelStore.remove(other)
                check(ModelStore.roots(directory).isEmpty() && root.exists())
                assertEquals(5L, ModelStore.budget(alias).charged)
                42
            }
            assertEquals(42, result)
            assertFalse(root.exists())
            assertEquals(0L, ModelStore.budget(directory).charged)
        } finally {
            java.nio.file.Files.deleteIfExists(alias.toPath())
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
            ModelStore.setLimit(directory, 8)
            assertEquals(ModelStore.Budget(3, 8), ModelStore.budget(directory))
            val admitted = CompletableDeferred<Unit>()
            val writer = launch {
                ModelStore.reserving(root, 5) {
                    File(root, "weights.bin").writeText("ab")
                    admitted.complete(Unit)
                    awaitCancellation()
                }
            }
            withTimeout(5000) { admitted.await() }
            assertEquals(8L, ModelStore.budget(directory).charged)
            try {
                ModelStore.reserving(other, 1) { fail("Overcommit") }
                fail("Missing quota error")
            } catch (_: IllegalStateException) {}
            writer.cancelAndJoin()
            assertEquals(5L, ModelStore.budget(directory).charged)
            ModelStore.withLease(root) {
                ModelStore.remove(root)
                assertEquals(5L, ModelStore.budget(directory).charged)
                assertThrows(IllegalStateException::class.java) { ModelStore.setLimit(directory, 4) }
            }
            ModelStore.reserving(other, 8) {}
            ModelStore.setLimit(directory, null)
            assertEquals(ModelStore.Budget(0, null), ModelStore.budget(directory))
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
                ModelStore.withLease(root) {
                    admitted.complete(Unit)
                    awaitCancellation()
                }
            }
            withTimeout(5000) { admitted.await() }
            ModelStore.remove(root)
            assertTrue(root.isDirectory)
            reader.cancelAndJoin()
            assertFalse(root.exists())
            check(root.mkdir())
            check(File(directory, ".delete-ModelLab").createNewFile())
            assertTrue(ModelStore.roots(directory).isEmpty())
            assertTrue(directory.list()!!.isEmpty())
        } finally {
            directory.deleteRecursively()
        }
    }
}
