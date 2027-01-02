package ai.nxrt

import java.util.concurrent.Executors
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext

sealed interface GenerationEvent {
    data class Token(val id: UInt, val text: String) : GenerationEvent
    data class Finished(val reason: FinishReason) : GenerationEvent
    enum class FinishReason(internal val code: Long) {
        MAX_TOKENS(1), EOS(2), STOP_SEQUENCE(3), LENGTH(4), INDENTATION_LIMIT(5),
        PREDICTION_TIME_LIMIT(6), TOOL_CALLS(7), OTHER(8)
    }
}

// Keep model access on its owner thread. Rust owns the stream and its output
// credit. A suspended collector can be cancelled without blocking that thread.
internal fun workflowExecutor() = Executors.newSingleThreadExecutor { task ->
    Thread(null, task, "NXRT Workflow", 8L * 1024 * 1024)
}

internal class DecoderOwner {
    private val executor = workflowExecutor()
    val dispatcher = executor.asCoroutineDispatcher()
    private val closed = CompletableDeferred<Unit>()
    private var release: (() -> Unit)? = null
    private var active: Job? = null

    fun close(destroy: () -> Unit) {
        val turn = synchronized(this) {
            if (release != null) return
            release = destroy
            if (active == null) destroyLater()
            active
        }
        // Cancellation handlers can run user code synchronously.
        turn?.cancel()
    }

    private fun destroyLater() {
        executor.execute {
            try {
                release!!.invoke()
                closed.complete(Unit)
            } catch (error: Throwable) {
                closed.completeExceptionally(error)
            }
        }
        dispatcher.close()
    }

    suspend fun awaitClosed() = closed.await()

    fun events(live: () -> Long, prompt: String, chat: Boolean, limit: Int,
               queueItems: Int, outputBytes: Int, onMetrics: ((StreamMetrics) -> Unit)?): Flow<GenerationEvent> = flow {
        require(limit > 0 && queueItems > 0 && outputBytes > 0) { "Use positive token and queue limits" }
        val input = prompt.encodeToByteArray(throwOnInvalidSequence = true)
        coroutineScope {
            synchronized(this@DecoderOwner) {
                check(release == null) { "Decoder closed" }
                check(active == null) { "Finish the active decoder stream first" }
                active = coroutineContext[Job]!!
            }
            try {
                // Cancellation at the dispatcher boundary must still deliver the
                // handle to stream(), whose finally block owns native release.
                val run = withContext(NonCancellable) {
                    withContext(dispatcher) {
                        StreamNative.startDecoder(live(), input, chat, limit, queueItems, outputBytes)
                    }
                }
                stream(run, onMetrics, {}) { handle ->
                    readStep<GenerationEvent>(handle, 4, terminal = { code ->
                        val reason = GenerationEvent.FinishReason.entries.firstOrNull { it.code == code }
                            ?: error("Unexpected decoder finish reason. Check the native SDK version.")
                        GenerationEvent.Finished(reason)
                    }) { text, info -> GenerationEvent.Token(info[4].toUInt(), text) }
                }
            } finally {
                synchronized(this@DecoderOwner) {
                    active = null
                    if (release != null) destroyLater()
                }
            }
        }
    }
}
