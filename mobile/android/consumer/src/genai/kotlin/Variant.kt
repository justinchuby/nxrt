package ai.nxrt.consumer

import ai.nxrt.GenerationEvent
import ai.nxrt.GenerationModel
import ai.nxrt.NxrtException
import android.content.Context
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.single
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

fun checkVariant(context: Context) {
    checkHub(context)
    checkText(context)
    val dir = File(context.cacheDir, "generation")
    val files = listOf("generation.nxrtpackage", "tiny-llm/inference_metadata.yaml",
        "tiny-llm/model.onnx.textproto", "tiny-llm/tokenizer.json")
    try {
        files.forEach { name ->
            val file = File(dir, name)
            file.parentFile!!.mkdirs()
            context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        runBlocking {
            withTimeout(30000L) {
                check(runCatching { GenerationModel.load(File(dir, "missing")) }.exceptionOrNull() is NxrtException)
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
                        val flow = model.generate(input, 3)
                        val events = flow.toList()
                        if (managed) {
                            check(events == listOf(
                                GenerationEvent.Token(4u, "reply"), GenerationEvent.Token(5u, ""),
                                GenerationEvent.Finished(GenerationEvent.FinishReason.EOS)))
                        } else {
                            check(events.size == 4)
                            check(events.last() == GenerationEvent.Finished(GenerationEvent.FinishReason.MAX_TOKENS))
                        }
                        check(flow.take(1).single() == events.first())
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
