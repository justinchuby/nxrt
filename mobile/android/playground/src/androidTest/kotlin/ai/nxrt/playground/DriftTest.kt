package ai.nxrt.playground

import ai.nxrt.NxrtException
import ai.nxrt.PlacementPolicy
import ai.nxrt.Session
import ai.nxrt.Tensor
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test

class DriftTest {
    @Test fun multiRowAttentionReusesReturnedKeyAndValue() {
        org.junit.Assume.assumeTrue(BuildConfig.BUNDLED_DRIFT_GLES)
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("attention", ".onnx.textproto", context.cacheDir)
        try {
            InstrumentationRegistry.getInstrumentation().context.assets.open("attention.onnx.textproto").use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
            val q = Tensor.floats(longArrayOf(1, 2, 4), floatArrayOf(0f, 0.5f, 1f, -1f, 1f, 0.5f, 0.25f, -0.5f))
            val k = Tensor.floats(longArrayOf(1, 2, 2), floatArrayOf(1f, 2f, 3f, 4f))
            val v = Tensor.floats(longArrayOf(1, 2, 2), floatArrayOf(2f, 4f, 8f, 16f))
            val past = Tensor.floats(longArrayOf(1, 2, 3, 1), FloatArray(6) { 1f })
            val names = listOf("y", "key", "value")
            fun run(session: Session): List<Map<String, Tensor>> {
                var key = past
                var value = past
                return List(3) { step ->
                    val inputs = mapOf("q" to q, "k" to k, "v" to v, "pk" to key, "pv" to value)
                    session.run(inputs, names).also { outputs ->
                        key = outputs.getValue("key")
                        value = outputs.getValue("value")
                        check(key.shape.contentEquals(longArrayOf(1, 2, 5L + 2L * step, 1)))
                        check(value.shape.contentEquals(key.shape))
                    }
                }
            }
            val reference = Session.open(file.absolutePath).use { run(it) }
            check(reference.first().getValue("y").toFloatArray().first() == 1.25f)
            Session.open(file.absolutePath, placement = PlacementPolicy.RequireDriftGles).use { drift ->
                val evidence = drift.preparationReport()
                check(evidence.requestedPlacement === PlacementPolicy.RequireDriftGles)
                check(evidence.unresolvedInputs.map { it.name }.toSet() == setOf("pk", "pv"))
                check(evidence.placement.fallbackReason == null && evidence.regions.first().provider == "ml_drift")
                run(drift).forEachIndexed { step, result ->
                    for (name in names) {
                        val actual = result.getValue(name).toFloatArray()
                        val expected = reference[step].getValue(name).toFloatArray()
                        check(actual.size == expected.size && actual.indices.all { i ->
                            kotlin.math.abs(actual[i] - expected[i]) < 1e-5f
                        }) { "$name mismatch at step $step" }
                    }
                }
            }
        } finally {
            file.delete()
        }
    }

    @Test fun bundledProvider() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("drift", ".nxrtpackage", context.cacheDir)
        try {
            context.assets.open("external.nxrtpackage").use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
            fun open() = Session.open(file.absolutePath, placement = PlacementPolicy.RequireDriftGles)
            if (!BuildConfig.BUNDLED_DRIFT_GLES) {
                val error = runCatching { open().close() }.exceptionOrNull()
                check(error is NxrtException && error.message.orEmpty().contains("libnxrt_ep_drift.so")) {
                    "Expected an unavailable bundled provider, got $error"
                }
                return
            }
            Session.open(file.absolutePath).use { cpu ->
                repeat(2) {
                    open().use { drift ->
                        val plan = drift.placement()
                        check(plan.fallbackReason == null && (plan.regions ?: 1L) > 0)
                        for (index in 0L until (plan.regions ?: 1L)) {
                            check(drift.executionRegion(index).provider == "ml_drift")
                        }
                        for (x in listOf(-1f, 0f, 3f)) {
                            val inputs = mapOf("X" to Tensor.floats(longArrayOf(1), floatArrayOf(x)))
                            fun evaluate(session: Session) =
                                session.run(inputs, listOf("Y")).getValue("Y").toFloatArray().single()
                            val reference = evaluate(cpu)
                            check(reference == x + 2f && evaluate(drift) == reference)
                        }
                    }
                }
            }
        } finally {
            file.delete()
        }
    }
}
