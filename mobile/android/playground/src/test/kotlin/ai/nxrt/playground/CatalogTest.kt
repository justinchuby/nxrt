package ai.nxrt.playground

import ai.nxrt.Tensor
import java.io.File
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test

class CatalogTest {
    @Test fun bundledWorkflowResources() {
        val stages = listOf("mnist", "mnli", "tiny", "mms", "normalize", "mobilenet", "kolam", "u2netp",
            "nemoFeatures", "nemo", "nanoFeatures", "nanoEncoder", "nanoDecoder",
            "starlingFeatures", "starlingEncoder", "starlingDecoder", "starlingJoiner")
        for (name in stages) {
            val resource = Stage::class.java.getResource("/$name/inference_metadata.json")
            assertNotNull(name, resource)
        }
    }

    @Test fun runCatalogStages() {
        val root = System.getenv("NXRT_CATALOG_ROOT")
        assumeTrue(root != null)
        fun open(name: String, execution: Stage.Execution = Stage.Execution.TENSORS): Stage {
            val files = File(root, name).listFiles()!!
            val graph = files.single { it.extension == "onnx" || it.extension == "textproto" }
            val data = files.singleOrNull { it.name.endsWith("_data") }
            val limit = if (name.startsWith("starling") && graph.extension == "onnx") graph.length() else null
            return Stage.open(name, graph.absolutePath, maxLoadBytes = limit, execution = execution,
                externalData = data?.let { it to it.name })
        }
        fun run(name: String, inputs: Map<String, Tensor>, vararg outputs: String, execution: Stage.Execution = Stage.Execution.TENSORS) =
            open(name, execution).use { stage ->
                stage.run(inputs, outputs.toList()).also { assertEquals(outputs.toSet(), it.keys) }
            }
        fun zeros(vararg dims: Long) = Tensor.floats(dims, FloatArray(dims.reduce(Long::times).toInt()))
        val rgb = Tensor(2, longArrayOf(1, 224, 224, 3), ByteArray(224 * 224 * 3))
        run("mobilenet", run("normalize", mapOf("rgb" to rgb), "input"), "output")
        run("mnist", mapOf("image" to zeros(1, 1, 28, 28)), "scores")
        run("u2netp", mapOf("canvas" to Tensor(2, longArrayOf(1, 320, 320, 3), ByteArray(320 * 320 * 3))), "mask")
        run("kolam", mapOf("noise" to zeros(1, 100)), "picture")
        fun ids(vararg values: Long) = Tensor.longs(longArrayOf(1, values.size.toLong()), values)
        val tokens = ids(1, 2, 3)
        val text = mapOf("input_ids" to tokens, "attention_mask" to ids(1, 1, 1))
        run("mms", text, "waveform", execution = Stage.Execution.PRIVATE_NODES)
        run("mnli", text + ("token_type_ids" to ids(0, 0, 1)), "logits")
        val audio = mapOf("pcm" to zeros(1, 16000))
        run("nemo", run("nemoFeatures", audio, "audio_signal", "length"), "logprobs")
        val block = run("starlingFeatures", mapOf("pcm" to zeros(7440)), "x")
        open("starlingEncoder", execution = Stage.Execution.FEEDBACK).use { encoder ->
            repeat(2) { encoder.run(block, listOf("encoder_out")) }
        }
        val prediction = run("starlingDecoder", mapOf("y" to ids(-1, 0)), "decoder_out")
        run("starlingJoiner", prediction + ("encoder_out" to zeros(1, 512)), "logit")
        val features = run("nanoFeatures", audio, "input_features")
        val encoded = run("nanoEncoder", features, "last_hidden_state", "word_timestamp_logits", "word_boundary_logits")
        open("nanoDecoder", execution = Stage.Execution.FEEDBACK).use { decoder ->
            decoder.workflow.reset()
            for (input in listOf(tokens, ids(1))) {
                decoder.run(mapOf("input_ids" to input, "encoder_hidden_states" to encoded.getValue("last_hidden_state")),
                    listOf("logits"))
            }
        }
    }

    @Test fun feedbackStaysInRustAndResets() {
        val root = System.getenv("NXRT_CATALOG_ROOT")
        assumeTrue(root != null)
        val model = File(root, "tiny").listFiles()!!.single { it.extension == "onnx" }
        Stage.open("tiny", model.path, execution = Stage.Execution.FEEDBACK).use { stage ->
            assertTrue(stage.workflow.info(50256).stop)
            assertEquals(50257, stage.workflow.info().vocabulary)
            val token = Tensor.longs(longArrayOf(1, 1), longArrayOf(1))
            val position = Tensor.longs(longArrayOf(1, 1), longArrayOf(0))
            fun step() = stage.run(mapOf("input_ids" to token, "position_ids" to position,
                "attention_mask" to token), listOf("logits")).getValue("logits").data
            val first = step()
            assertEquals(4096L, stage.workflow.info().feedbackBytes)
            stage.workflow.reset()
            assertEquals(0L, stage.workflow.info().feedbackBytes)
            assertArrayEquals(first, step())
        }
    }
}
