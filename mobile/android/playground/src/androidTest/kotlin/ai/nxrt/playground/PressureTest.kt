package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.NxrtException
import ai.nxrt.Session
import ai.nxrt.Tensor
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Test

class PressureTest {
    @Test fun inFlightPressure() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("attention", ".onnx.textproto", instrumentation.targetContext.cacheDir)
        try {
            instrumentation.context.assets.open("attention.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            exercise(file, cancel = false)
            exercise(file, cancel = true)
        } finally {
            file.delete()
        }
    }

    private suspend fun exercise(file: File, cancel: Boolean) = coroutineScope {
        val rows = 262144
        val past = longArrayOf(1, 2, rows.toLong(), 1)
        val feeds = mapOf(
            "q" to Tensor.floats(longArrayOf(1, 2, 4), FloatArray(8)),
            "k" to Tensor.floats(longArrayOf(1, 2, 2), floatArrayOf(1f, 2f, 3f, 4f)),
            "v" to Tensor.floats(longArrayOf(1, 2, 2), floatArrayOf(5f, 6f, 7f, 8f)),
            "pk" to Tensor.floats(past, FloatArray(2 * rows)),
            "pv" to Tensor.floats(past, FloatArray(2 * rows) { 1f })
        )
        val outputs = listOf("y", "key", "value")
        val ready = CompletableDeferred<Unit>()
        var published: Map<String, Tensor>? = null
        var closed = false
        ConcurrencyLimiter(1).use { host ->
            // Keep the complete synchronous session lifetime on its owner thread.
            val job = launch(Dispatchers.IO) {
                val session = Session.open(file.absolutePath, diagnostics = true, admission = host)
                try {
                    ready.complete(Unit)
                    val result = session.run(feeds, outputs)
                    check(session.diagnostics().successfulRuns == 1L)
                    ensureActive()
                    published = result
                    val refusal = runCatching { session.run(feeds, outputs) }.exceptionOrNull()
                    check(refusal is NxrtException && refusal.message.orEmpty().contains("admission denied"))
                } finally {
                    session.close()
                    closed = true
                }
            }
            withTimeout(5000) { ready.await() }
            val start = System.nanoTime()
            while (host.snapshot().active == 0 && job.isActive && System.nanoTime() - start < 5_000_000_000L) {
                Thread.yield()
            }
            host.setLimit(0)
            if (cancel) job.cancel()
            check(host.snapshot() == ConcurrencyLimiter.Snapshot(0, 1)) { "Pressure must overlap the admitted run" }
            job.join()
            check(host.snapshot().active == 0)
            check(closed && job.isCancelled == cancel)
        }
        if (cancel) {
            check(published == null)
        } else {
            val tensors = checkNotNull(published)
            val shape = longArrayOf(1, 2, rows + 2L, 1)
            fun verify(name: String, pastValue: Float, tail: FloatArray) {
                val tensor = tensors.getValue(name)
                check(tensor.shape.contentEquals(shape))
                val prefix = FloatArray(rows) { pastValue }
                val expected = prefix + floatArrayOf(tail[0], tail[2]) + prefix + floatArrayOf(tail[1], tail[3])
                check(tensor.toFloatArray().contentEquals(expected))
            }
            verify("key", 0f, floatArrayOf(1f, 2f, 3f, 4f))
            verify("value", 1f, floatArrayOf(5f, 6f, 7f, 8f))
        }
    }
}
