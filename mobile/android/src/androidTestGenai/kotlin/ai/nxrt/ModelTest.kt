package ai.nxrt

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import org.json.JSONArray
import org.junit.Test

class ModelTest {
    @Test
    fun inspectPrepareAndRun() {
        val test = InstrumentationRegistry.getInstrumentation()
        val root = File(test.targetContext.cacheDir, UUID.randomUUID().toString())
        check(root.mkdir())
        try {
            val doc = """{"schema_version":"v2","pipeline":{"workflow":{
      "publication_mode":"commit_only",
      "inputs":{"signal":{"source":{"kind":"application","name":"pixels"},"role":{"kind":"opaque"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "outputs":{"scores":{"role":"tensor","stage":"pre_adapter","family":{"kind":"materialized"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "components":{"activation":{"implementation":{"kind":"onnx","artifact":"model.onnx.textproto"}}},
      "steps":[{"kind":"invoke","component":"activation","inputs":{"X":"signal"},"outputs":{"Y":"result"}},
               {"kind":"emit","output":"scores","value":"result","mode":"replace"}]
    }}}"""
            File(root, "inference_metadata.json").writeText(doc)
            test.context.assets.open("relu.onnx.textproto").use { graph ->
                File(root, "model.onnx.textproto").outputStream().use { graph.copyTo(it) }
            }
            val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 2f, 0f, 3f))
            val prepared = Model.inspect(root.absolutePath).use { model ->
                val entry = model.descriptors.single()
                check(entry.entry == null && entry.contract == "nxrt.tensor" && entry.version == 1)
                check(entry.status == "needs_preparation")
                val io = JSONArray(model.descriptorJson).getJSONObject(0)
                    .getJSONObject("availability").getJSONObject("io")
                check(io.getJSONObject("inputs").has("pixels") && io.getJSONObject("outputs").has("scores"))
                val tensors = model.prepareTensors()
                check(runCatching { model.prepareTensors() }.exceptionOrNull() is NxrtException)
                check(runCatching { tensors.run(mapOf("X" to input), listOf("scores")) }.exceptionOrNull() is NxrtException)
                repeat(2) {
                    val scores = tensors.run(mapOf("pixels" to input), listOf("scores")).getValue("scores")
                    check(scores.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f)))
                }
                tensors
            }
            check(runCatching { prepared.run(mapOf("pixels" to input), listOf("scores")) }.isFailure)
        } finally {
            root.deleteRecursively()
        }
    }
}
