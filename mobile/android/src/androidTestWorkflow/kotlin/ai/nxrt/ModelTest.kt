package ai.nxrt

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import org.junit.Test

class ModelTest {
    @Test
    fun inspectPrepareAndRun() {
        val test = InstrumentationRegistry.getInstrumentation()
        val root = File(test.targetContext.cacheDir, UUID.randomUUID().toString())
        check(root.mkdir())
        try {
            test.context.assets.open("tests/classifier.json").use { metadata ->
                File(root, "inference_metadata.json").outputStream().use { metadata.copyTo(it) }
            }
            test.context.assets.open("relu.onnx.textproto").use { graph ->
                File(root, "model.onnx.textproto").outputStream().use { graph.copyTo(it) }
            }
            val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 2f, 0f, 3f))
            val prepared = Model.inspect(root.absolutePath).use { model ->
                val entry = model.descriptors.single { it.contract == "nxrt.tensor" }
                check(entry.entry == "main" && entry.version == 1)
                check(entry.status == "needs_preparation")
                val io = checkNotNull(entry.tensors)
                check(io.inputs.keys.single() == "pixels" && io.outputs.keys.single() == "scores")
                val tensors = model.prepareTensors()
                check(runCatching { model.prepareTensors() }.exceptionOrNull() is NxrtException)
                check(runCatching { tensors.run(mapOf("X" to input), listOf("scores")) }.exceptionOrNull() is NxrtException)
                check(runCatching { tensors.run(mapOf("pixels" to input), listOf("Y")) }.exceptionOrNull() is NxrtException)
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
