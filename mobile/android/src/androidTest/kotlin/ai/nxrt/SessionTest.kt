package ai.nxrt

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SessionTest {
    @Test
    fun packagedGraphs() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        packagedGraphsSmoke(instrumentation.targetContext.cacheDir) { instrumentation.context.assets.open(it) }
    }

    @Test
    fun runsOnDevice() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val model = File(instrumentation.targetContext.cacheDir, "relu🍏.onnx.textproto")
        try {
            instrumentation.context.assets.open("relu.onnx.textproto").use { stream ->
                model.outputStream().use { stream.copyTo(it) }
            }
            smoke(model.absolutePath)
            instrumentation.context.assets.open("history.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            historySmoke(model.absolutePath)
            instrumentation.context.assets.open("accumulator.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            accumulatorSmoke(model.absolutePath)
        } finally {
            model.delete()
        }
    }

    @Test
    fun validationRequiresAnExactScope() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val model = File.createTempFile("validation", ".onnx.textproto", instrumentation.targetContext.cacheDir)
        val fields = listOf("artifact", "none", "graph", "zeros/1x4", "float32", "build", "device", "os",
            "cpu", "default", "limit/2", "reference")
        fun scope(report: PreparationReport, v: List<String> = fields) =
            ValidationScope.create(report, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11])
        try {
            instrumentation.context.assets.open("relu.onnx.textproto").use { stream ->
                model.outputStream().use { stream.copyTo(it) }
            }
            val record = Session.open(model.absolutePath, diagnostics = true).use {
                val original = checkNotNull(scope(it.preparationReport()))
                check(original.record(ValidationScope.Outcome.Agreed, it.diagnostics()) == null)
                val x = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
                val y = it.run(mapOf("X" to x), listOf("Y")).getValue("Y")
                check(y.toFloatArray().contentEquals(floatArrayOf(0f, 0f, 2f, 3f)))
                val stats = it.diagnostics()
                val mismatch = checkNotNull(original.record(ValidationScope.Outcome.Differed, stats))
                check(original.previous(mismatch) == ValidationScope.Outcome.Differed)
                checkNotNull(original.record(ValidationScope.Outcome.Agreed, stats))
            }
            Session.open(model.absolutePath).use {
                val report = it.preparationReport()
                val fresh = checkNotNull(scope(report))
                check(record.size == 32 && fresh.previous(record) == ValidationScope.Outcome.Agreed)
                check(fresh.previous(ByteArray(32)) == null && fresh.previous(record.copyOf(31)) == null)
                for (i in fields.indices) {
                    val changed = fields.toMutableList()
                    changed[i] += "2"
                    check(scope(report, changed)?.previous(record) == null)
                    changed[i] = ""
                    check(scope(report, changed) == null)
                }
            }
            Session.open(model.absolutePath, placement = PlacementPolicy.Require(ExecutionDevice.CPU)).use {
                check(scope(it.preparationReport())?.previous(record) == null)
            }
            Session.open(model.absolutePath, placement = PlacementPolicy.Prefer(ExecutionDevice.QNN)).use {
                check(scope(it.preparationReport()) == null)
            }
        } finally {
            model.delete()
        }
    }
}
