package ai.nxrt.consumer

import ai.nxrt.ChatMessage
import ai.nxrt.ModelStore
import ai.nxrt.GenerationEvent
import ai.nxrt.Model
import ai.nxrt.NxrtException
import ai.nxrt.StreamMetrics
import ai.nxrt.Tensor
import ai.nxrt.Workflow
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

fun checkDecoders(context: Context) {
    val dir = File(context.cacheDir, "generation")
    val files = listOf("workflow/inference_metadata.json", "workflow/model.onnx.textproto",
        "chat.nxrtpackage", "generation.nxrtpackage", "tiny-llm/inference_metadata.yaml",
        "tiny-llm/model.onnx.textproto", "tiny-llm/tokenizer.json")
    try {
        files.forEach { name ->
            val file = File(dir, name)
            file.parentFile!!.mkdirs()
            context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        // Own the Workflow on this worker for its full lifetime.
        val workflow = Workflow.open(File(dir, "workflow").absolutePath)
        workflow.use {
            val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f))
            val names = listOf("scores")
            check(runCatching { it.run(mapOf("X" to input), names) }.exceptionOrNull() is NxrtException)
            for (pass in 0..1) {
                if (pass == 1) it.reset()
                val scores = it.run(mapOf("pixels" to input), names).getValue("scores").toFloatArray()
                check(scores.contentEquals(floatArrayOf(0f, 0f, 2f, 3f)))
            }
        }
        check(runCatching { workflow.reset() }.exceptionOrNull() is IllegalStateException)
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
                check(runCatching { Model.openDecoder(File(dir, "missing")) }.exceptionOrNull() is NxrtException)
                Model.withDecoder(File(dir, "chat.nxrtpackage")) { model ->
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
                    val held = CompletableDeferred<Model>()
                    val scoped = launch {
                        Model.withDecoder(file) { model ->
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
                        Model.withDecoder(file) { model ->
                            model.generate(input, 3).collect { error("scoped failure") }
                        }
                    }
                    check(failure.exceptionOrNull()?.message == "scoped failure")
                    Model.withDecoder(file) { model ->
                        val user = ChatMessage(ChatMessage.Role.USER, "hello")
                        val history = mutableListOf(user)
                        val chat = model.chat(history, 3)
                        history.clear()
                        check(runCatching { model.chat(history).toList() }.exceptionOrNull() is NxrtException)
                        val raw = model.generate(input, 3)
                        val flow = if (managed) chat else raw
                        val events = flow.toList()
                        var output: StreamMetrics.Queue? = null
                        val measured = model.generate(input, 3, queueItems = 1, outputBytes = 4096) {
                            output = it.output
                        }.toList()
                        check(measured == events)
                        val queue = checkNotNull(output)
                        check(queue.peakItems == 1L && queue.peakBytes in 1L..4096L)
                        check(queue.accepted == events.size - 1L)
                        check(runCatching { model.generate(input, 3, outputBytes = 1).toList() }
                            .exceptionOrNull() is NxrtException)
                        check(raw.toList() == events)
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
