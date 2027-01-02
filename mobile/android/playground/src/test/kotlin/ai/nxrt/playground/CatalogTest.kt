package ai.nxrt.playground

import ai.nxrt.Tensor
import java.io.File
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test

class CatalogTest {
    @Test fun logicalFeedbackBounds() {
        val choice = ai.nxrt.Model.GenerationChoice(null, "generate", false, 2)
        assertEquals(null, choice.feedbackBytes(1))
        assertEquals(0L, choice.copy(feedbackBytesPerRow = 0).feedbackBytes(2))
        val large = choice.copy(feedbackBytesPerRow = Long.MAX_VALUE)
        assertEquals(Long.MAX_VALUE, large.feedbackBytes(1))
        assertEquals(null, large.feedbackBytes(2))
        assertEquals(null, large.feedbackBytes(-1))
    }

    @Test fun storyBudgetUsesDeclaredContext() {
        for ((rows, prompt, output) in listOf(Triple(1, 1, 1), Triple(6, 1, 6),
                Triple(32, 1, 32), Triple(33, 2, 32), Triple(95, 64, 32), Triple(4096, 4065, 32))) {
            val plan = ai.nxrt.Model.GenerationChoice("step", "generate", false, rows.toLong()).budget(32)
            assertEquals(prompt, plan.prompt)
            assertEquals(output, plan.output)
            assertEquals(rows, plan.prompt + plan.output - 1)
        }
    }

    @Test fun cancelAndReopenStagedWorkflow() = runBlocking {
        val root = System.getenv("NXRT_CATALOG_ROOT")
        assumeTrue(root != null)
        val graph = File(root, "mnist").listFiles()!!.single { it.extension == "onnx" }
        val caller = Thread.currentThread()
        val ready = CompletableDeferred<Unit>()
        val run = launch {
            Stage.withModel("mnist", graph) { model ->
                val worker = Thread.currentThread()
                assertNotSame(caller, worker)
                model.prepareTensors()
                yield()
                assertSame(worker, Thread.currentThread())
                ready.complete(Unit)
                awaitCancellation()
            }
        }
        withTimeout(10_000) {
            ready.await()
            run.cancelAndJoin()
        }
        assertTrue(run.isCancelled)
        Stage.withModel("mnist", graph) { it.prepareTensors(); Unit }
    }

    @Test fun bundledWorkflowResources() {
        val stages = listOf("mnist", "mnli", "tiny", "mms", "normalize", "mobilenet", "kolam", "u2netp",
            "nemoFeatures", "nemo", "nanoFeatures", "nanoEncoder", "nanoDecoder",
            "starlingFeatures", "starlingEncoder", "starlingDecoder", "starlingJoiner")
        for (name in stages) {
            val resource = Stage::class.java.getResource("/$name/inference_metadata.json")
            assertNotNull(name, resource)
        }
    }

    @Test fun runCatalogStages() = runBlocking {
        val root = System.getenv("NXRT_CATALOG_ROOT")
        assumeTrue(root != null)
        suspend fun <T> withProgram(name: String, contract: String = "nxrt.tensor", body: (ai.nxrt.TensorModel) -> T): T {
            val files = File(root, name).listFiles()!!
            val graph = files.single { it.extension == "onnx" || it.extension == "textproto" }
            val data = files.singleOrNull { it.name.endsWith("_data") || it.name in setOf("vocab.json", "pair.json") }
            val limit = if (name.startsWith("starling") && graph.extension == "onnx") graph.length() else null
            return Stage.withModel(name, graph, maxLoadBytes = limit, sidecar = data?.let { it to it.name }) {
                body(it.prepareTensors(contract = contract))
            }
        }
        suspend fun run(name: String, inputs: Map<String, Tensor>, vararg outputs: String) =
            withProgram(name) { stage ->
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
        run("mms", text, "waveform")
        run("mnli", text + ("token_type_ids" to ids(0, 0, 1)), "logits")
        val audio = mapOf("pcm" to zeros(1, 16000))
        run("nemo", run("nemoFeatures", audio, "audio_signal", "length"), "logprobs")
        val block = run("starlingFeatures", mapOf("pcm" to zeros(7440)), "x")
        withProgram("starlingEncoder", "pkg.nxrt.tensor_feedback") { encoder ->
            for (expected in listOf(16L, 32L)) {
                val result = encoder.run(block, listOf("encoder_out", "cache115"))
                assertEquals(expected, result.getValue("cache115").toLongArray().single())
            }
        }
        val prediction = run("starlingDecoder", mapOf("y" to ids(-1, 0)), "decoder_out")
        run("starlingJoiner", prediction + ("encoder_out" to zeros(1, 512)), "logit")
        val features = run("nanoFeatures", audio, "input_features")
        val encoded = run("nanoEncoder", features, "last_hidden_state", "word_timestamp_logits", "word_boundary_logits")
        repeat(2) {
            withProgram("nanoDecoder", "pkg.nxrt.tensor_feedback") { decoder ->
                for ((index, input) in listOf(tokens, ids(1)).withIndex()) {
                    val result = decoder.run(mapOf("input_ids" to input, "encoder_hidden_states" to encoded.getValue("last_hidden_state")),
                        listOf("logits", "cache0"))
                    assertEquals(3L + index, result.getValue("cache0").shape[2])
                }
            }
        }
    }

    @Test fun feedbackStaysInRustAndResets() = runBlocking {
        val root = System.getenv("NXRT_CATALOG_ROOT")
        assumeTrue(root != null)
        val model = File(root, "tiny").listFiles()!!.single { it.extension == "onnx" }
        Stage.withModel("tiny", model, sidecar = File(root, "tiny/text.json") to "text.json") { packageModel ->
            val view = packageModel.descriptors.single { it.contract == "nxrt.tensor" }.generation.getValue("generate")
            assertEquals(listOf(50256L), view.stopIds)
            assertEquals(50257L, view.vocabSize)
            val prepared = packageModel.prepareTensors()
            val token = Tensor.longs(longArrayOf(1, 1), longArrayOf(1))
            val position = Tensor.longs(longArrayOf(1, 1), longArrayOf(0))
            val inputs = mapOf("input_ids" to token, "position_ids" to position, "attention_mask" to token) +
                (0 until 16).associate { "cache$it" to Tensor.floats(longArrayOf(1, 16, 0, 4), FloatArray(0)) }
            fun logits() = prepared.run(inputs, listOf("logits")).getValue("logits").data
            suspend fun generate(): List<Long> {
                val events = prepared.tokens("Once upon a time", "generate", 4, 3).toList()
                assertEquals(3, events.size)
                return events.mapIndexed { index, event ->
                    assertEquals(4L + index, event.consumed)
                    assertEquals(event.consumed * 4096, event.feedbackBytes)
                    event.token
                }
            }
            val first = logits()
            assertEquals(generate(), generate())
            assertArrayEquals(first, logits())
        }
    }
}
