package ai.nxrt.consumer

import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.ChatMessage
import ai.nxrt.Model
import ai.nxrt.PreviewDecision
import ai.nxrt.Publication.Kind
import ai.nxrt.Publication.Operation
import ai.nxrt.ModelStore
import ai.nxrt.Tensor
import ai.nxrt.TensorChunk
import ai.nxrt.Workflow
import ai.nxrt.GenerationEvent
import ai.nxrt.GenerationModel
import ai.nxrt.NxrtException
import android.content.Context
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

private fun checkInspectedTensors(context: Context) {
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "normalize").toFile()
    try {
        for ((asset, name) in listOf("inference_metadata.json" to "inference_metadata.json",
            "mobilenet_input.onnx.textproto" to "model.onnx.textproto")) {
            context.assets.open(asset).use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        val rgb = Tensor(2, longArrayOf(1, 224, 224, 3), ByteArray(224 * 224 * 3))
        val inputs = mapOf("rgb" to rgb)
        val outputs = listOf("input")
        val direct = Workflow.open(root.path).use { it.run(inputs, outputs).getValue("input").toFloatArray() }
        Model.inspect(root.path, placement = PlacementPolicy.Require(ExecutionDevice.WEBGPU)).use {
            check(it.descriptors.single().field == "execution.device")
        }
        Model.inspect(root.path, placement = PlacementPolicy.Prefer(ExecutionDevice.WEBGPU)).use { model ->
            val execution = model.descriptors.single().execution
            check(execution.device == "cpu:0" && execution.fallback != null)
            check(execution.workflowIOBytes == 224L * 224 * 3 * 5)
            check(model.speech == null && model.descriptors.single().contract == "nxrt.tensor")
            val prepared = model.prepareTensors()
            repeat(2) {
                val result = prepared.run(inputs, outputs).getValue("input")
                check(result.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
                check(result.toFloatArray().contentEquals(direct))
            }
        }
        for ((asset, name) in listOf("classifier.json" to "inference_metadata.json",
            "relu.onnx.textproto" to "model.onnx.textproto")) {
            context.assets.open(asset).use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        val pixels = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 2f, 0f, 3f))
        Model.inspect(root.path).use { model ->
            val stream = model.prepareTensorStream()
            runBlocking {
                withTimeout(15_000) {
                    val calls = stream.map(kotlinx.coroutines.flow.flowOf(pixels, pixels, pixels),
                        "pixels", "scores", 16, 16, queueItems = 1)
                    check(calls.take(1).toList().size == 1)
                    val all = calls.toList()
                    check(all.size == 3 && all.all {
                        it.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f))
                    })
                }
            }
        }
        Model.inspect(root.path).use { model ->
            val upload = model.prepareUpload()
            runBlocking {
                withTimeout(15_000) {
                    for (offset in listOf(1L, 2L)) {
                        val chunks = kotlinx.coroutines.flow.flowOf(
                            TensorChunk(0, Tensor.floats(longArrayOf(2), floatArrayOf(-1f, 2f))),
                            TensorChunk(offset, Tensor.floats(longArrayOf(2), floatArrayOf(0f, 3f)))
                        )
                        try {
                            val result = upload.upload(chunks, "pixels", listOf("scores"), 16, 8, 16,
                                queueItems = 1)
                            check(offset == 2L && result.getValue("scores").toFloatArray()
                                .contentEquals(floatArrayOf(0f, 2f, 0f, 3f)))
                        } catch (e: NxrtException) {
                            check(offset == 1L && e.message.orEmpty().contains("resume at 2"))
                        }
                    }
                }
            }
        }
        val ranking = Model.inspect(root.path).use { it.prepareClassifier().classify(pixels) }
        check(ranking.indices.contentEquals(longArrayOf(3, 1, 0, 2)))
        Model.inspect(root.path).use { model ->
            val dynamic = model.prepareTensors(contract = "pkg.nxrt.classification")
            val result = dynamic.run(mapOf("input" to pixels), listOf("probabilities"))
            check(result.getValue("probabilities").toFloatArray().contentEquals(ranking.probabilities))
        }
        context.assets.open("publications.json").use { input ->
            root.resolve("inference_metadata.json").outputStream().use { input.copyTo(it) }
        }
        val records = Model.inspect(root.path).use { model ->
            check(model.descriptors.single().contract == "nxrt.publications")
            val journal = model.preparePublications()
            val feeds = mapOf("pixels" to pixels)
            try {
                journal.run(feeds, 5, 47)
                error("Oversized journal committed")
            } catch (error: NxrtException) {
                check(error.message.orEmpty().contains("before commit"))
            }
            journal.run(feeds, 5, 48)
        }
        check(records.map { it.kind } == listOf(Kind.MATERIALIZED, Kind.EVENT, Kind.REVISION, Kind.REVISION))
        check(records.map { it.output } == listOf("scores", "pulse", "draft", "draft"))
        check(records.map { it.operation } == listOf(Operation.REPLACE, Operation.NONE, Operation.APPEND, Operation.FINALIZE))
        check(records.none { it.provisional })
        check(records[1].sequence == 1uL && records[1].stream == "pulse")
        check(records[2].lineage == records[3].base && records[3].revision == 2uL)
        check(records[2].transaction == records[3].transaction && records[3].payload == null)
        records.take(3).forEach { check(it.payload!!.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f))) }
        context.assets.open("revisions.json").use { input ->
            root.resolve("inference_metadata.json").outputStream().use { input.copyTo(it) }
        }
        val trace = Model.inspect(root.path).use { model ->
            model.preparePublications().run(mapOf("pixels" to pixels), 2, 16)
        }
        check(trace.map { it.kind } == listOf(Kind.REVISION, Kind.REVISION, Kind.COMMIT))
        check(trace.map { it.provisional } == listOf(true, true, false))
        check(trace.all { it.transaction == trace[2].transaction })
        check(trace[1].operation == Operation.FINALIZE && trace[2].payload == null)
        Model.inspect(root.path).use { model ->
            val live = model.preparePreview()
            for (proceed in listOf(false, true)) {
                val seen = mutableListOf<ULong>()
                val result = live.preview(mapOf("pixels" to pixels), 2, 16, 16) { row ->
                    check(row.kind == Kind.REVISION && row.provisional && row.output == "draft")
                    seen.add(row.transaction)
                    proceed
                }
                check(seen.size == (if (proceed) 2 else 1) && seen.all { it == result.transaction })
                when (val outcome = result.outcome) {
                    PreviewDecision.Committed -> check(proceed)
                    is PreviewDecision.Aborted -> {
                        check(!proceed && outcome.reason == PreviewDecision.Reason.CANCELLATION)
                        check(outcome.cursors.single().let { it.output == "draft" && it.head == 0uL })
                    }
                }
            }
        }
    } finally {
        root.deleteRecursively()
    }
}

fun checkVariant(context: Context) {
    checkInspectedTensors(context)
    checkHub(context)
    checkText(context)
    val dir = File(context.cacheDir, "generation")
    val files = listOf("chat.nxrtpackage", "generation.nxrtpackage", "tiny-llm/inference_metadata.yaml",
        "tiny-llm/model.onnx.textproto", "tiny-llm/tokenizer.json")
    try {
        files.forEach { name ->
            val file = File(dir, name)
            file.parentFile!!.mkdirs()
            context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        runBlocking {
            val library = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "library").toFile()
            try {
                val stage = File(library, "stage")
                check(stage.mkdir())
                File(dir, "chat.nxrtpackage").copyTo(File(stage, "chat.nxrtpackage"))
                val bytes = ModelStore.payload(stage)
                ModelStore.setLimit(library, bytes)
                val root = ModelStore.publish(stage)
                ModelStore.withLease(root) {
                    ModelStore.remove(root)
                    check(ModelStore.roots(library).isEmpty())
                    check(File(root, "chat.nxrtpackage").length() == bytes)
                }
                check(ModelStore.budget(library).charged == 0L && !root.exists())
            } finally {
                library.deleteRecursively()
            }
            withTimeout(30000L) {
                check(runCatching { GenerationModel.load(File(dir, "missing")) }.exceptionOrNull() is NxrtException)
                GenerationModel.withModel(File(dir, "chat.nxrtpackage")) { model ->
                    val first = ChatMessage(ChatMessage.Role.USER, "hello")
                    val next = ChatMessage(ChatMessage.Role.USER, "hello hello")
                    val reply = GenerationEvent.Token(4u, "reply")
                    val eos = listOf(GenerationEvent.Token(5u, ""),
                        GenerationEvent.Finished(GenerationEvent.FinishReason.EOS))
                    check(model.chat(listOf(first), 4).toList() == listOf(reply) + eos)
                    val turns = listOf(first, ChatMessage(ChatMessage.Role.ASSISTANT, "reply"), next)
                    check(model.chat(turns, 4).toList() == listOf(reply) + eos)
                    check(model.chat(listOf(next), 4).toList() ==
                        listOf(reply, GenerationEvent.Token(4u, " reply")) + eos)
                }
                for (managed in listOf(false, true)) {
                    val input = if (managed) "user hello assistant" else "a"
                    val file = File(dir, if (managed) "generation.nxrtpackage" else "tiny-llm")
                    val held = CompletableDeferred<GenerationModel>()
                    val scoped = launch {
                        GenerationModel.withModel(file) { model ->
                            model.generate(input, 3).collect {
                                held.complete(model)
                                awaitCancellation()
                            }
                        }
                    }
                    val cancelledModel = held.await()
                    scoped.cancelAndJoin()
                    cancelledModel.awaitClosed()
                    check(runCatching { cancelledModel.generate(input).toList() }.exceptionOrNull() is IllegalStateException)
                    val failure = runCatching {
                        GenerationModel.withModel(file) { model ->
                            model.generate(input, 3).collect { error("scoped failure") }
                        }
                    }
                    check(failure.exceptionOrNull()?.message == "scoped failure")
                    GenerationModel.withModel(file) { model ->
                        val user = ChatMessage(ChatMessage.Role.USER, "hello")
                        val history = mutableListOf(user)
                        val chat = model.chat(history, 3)
                        history.clear()
                        check(runCatching { model.chat(history).toList() }.exceptionOrNull() is NxrtException)
                        val raw = model.generate(input, 3)
                        val flow = if (managed) chat else raw
                        val events = flow.toList()
                        if (managed) {
                            check(raw.toList() == events)
                            val turns = listOf(user, ChatMessage(ChatMessage.Role.ASSISTANT, "reply"), user)
                            // The full history exceeds this fixture's exact [1, 3] prompt contract.
                            check(runCatching { model.chat(turns, 3).toList() }.exceptionOrNull() is NxrtException)
                            check(events == listOf(
                                GenerationEvent.Token(4u, "reply"), GenerationEvent.Token(5u, ""),
                                GenerationEvent.Finished(GenerationEvent.FinishReason.EOS)))
                        } else {
                            check(runCatching { chat.toList() }.exceptionOrNull() is NxrtException)
                            check(events.size == 4)
                            check(events.last() == GenerationEvent.Finished(GenerationEvent.FinishReason.MAX_TOKENS))
                        }
                        for (count in 1..2) {
                            check(flow.take(count).toList() == events.take(count))
                            check(flow.toList() == events)
                        }
                        val downstream = runCatching { flow.collect { error("downstream") } }.exceptionOrNull()
                        check(downstream?.message == "downstream")
                        check(flow.toList() == events)
                        val received = CompletableDeferred<Unit>()
                        val cancelled = launch {
                            flow.collect {
                                received.complete(Unit)
                                awaitCancellation()
                            }
                        }
                        received.await()
                        cancelled.cancelAndJoin()
                        check(flow.toList() == events)
                        val ready = CompletableDeferred<Unit>()
                        val paused = launch {
                            flow.collect {
                                ready.complete(Unit)
                                awaitCancellation()
                            }
                        }
                        ready.await()
                        check(runCatching { flow.toList() }.exceptionOrNull() is IllegalStateException)
                        model.close()
                        model.awaitClosed()
                        paused.cancelAndJoin()
                        check(runCatching { flow.toList() }.exceptionOrNull() is IllegalStateException)
                    }
                }
            }
        }
    } finally {
        dir.deleteRecursively()
    }
}
