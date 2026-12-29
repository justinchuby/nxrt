package ai.nxrt

import java.io.Closeable
import java.io.File
import java.util.concurrent.Executors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** A text turn in a complete conversation supplied to a package template. */
data class ChatMessage(val role: Role, val content: String) {
    enum class Role(internal val wire: String) { SYSTEM("system"), USER("user"), ASSISTANT("assistant") }
}

/** Directory claims only. Load the verified package before trusting its contents. */
class PackagePreview private constructor(
    val entries: Long, val declaredBytes: ULong, val hasManifest: Boolean, val metadataDocuments: Long
) {
    companion object {
        fun fromTail(tail: ByteArray, totalBytes: Long): PackagePreview {
            require(tail.size in 1..262144 && totalBytes >= tail.size) { "Invalid package preview size" }
            val raw = generationNative.previewPackage(tail, totalBytes)
            return PackagePreview(raw[0], raw[1].toULong(), raw[2] != 0L, raw[3])
        }
    }
}

sealed interface GenerationEvent {
    data class Token(val id: UInt, val text: String) : GenerationEvent
    data class Finished(val reason: FinishReason) : GenerationEvent
    enum class FinishReason { MAX_TOKENS, EOS, STOP_SEQUENCE, LENGTH, INDENTATION_LIMIT,
        PREDICTION_TIME_LIMIT, TOOL_CALLS, OTHER }
}

/** Owns a decoder on a private native thread. Close with use {}. */
class GenerationModel private constructor() : Closeable {
    private val owner = Executors.newSingleThreadExecutor { task ->
        Thread(null, task, "NXRT generation", 8L * 1024 * 1024)
    }
    private val dispatcher = owner.asCoroutineDispatcher()
    private val closed = CompletableDeferred<Unit>()
    private var closing = false
    private var active: Turn? = null
    private var engine = 0L // Owner thread only.

    companion object {
        /** Checks the default managed workflow without binding sessions or testing device support. */
        suspend fun checkTextGeneration(file: File) = withContext(kotlinx.coroutines.Dispatchers.IO) {
            generationNative.checkTextGeneration(file.absolutePath.utf8("Model path"))
        }

        suspend fun load(file: File): GenerationModel {
            val path = file.absolutePath.utf8("Model path")
            val model = GenerationModel()
            try {
                withContext(model.dispatcher) { model.engine = generationNative.open(path) }
                currentCoroutineContext().ensureActive()
                return model
            } catch (error: Throwable) {
                model.closeAndWait()
                throw error
            }
        }

        /** Complete native teardown before returning a value or propagating cancellation. */
        suspend fun <T> withModel(file: File, block: suspend (GenerationModel) -> T): T {
            val model = load(file)
            try {
                return block(model)
            } finally {
                model.closeAndWait()
            }
        }
    }

    private suspend fun closeAndWait() {
        close()
        withContext(NonCancellable) { awaitClosed() }
    }

    /** Cold flow. Each collection starts a new turn and only one can run at once. */
    fun generate(prompt: String, maxNewTokens: Int = 128): Flow<GenerationEvent> =
        stream(maxNewTokens, chat = false) { prompt }

    /** Stream a reply using package.prompt_template. Each call snapshots the complete history. */
    fun chat(messages: List<ChatMessage>, maxNewTokens: Int = 128): Flow<GenerationEvent> {
        val history = messages.toList()
        return stream(maxNewTokens, chat = true) {
            val array = JSONArray()
            for (message in history) {
                array.put(JSONObject().put("role", message.role.wire).put("content", message.content))
            }
            array.toString()
        }
    }

    private fun stream(maxNewTokens: Int, chat: Boolean, prompt: () -> String): Flow<GenerationEvent> = flow {
        require(maxNewTokens > 0) { "Use a positive maxNewTokens for text generation" }
        val turn = Turn()
        coroutineScope {
            val producer = synchronized(this@GenerationModel) {
                check(!closing) { "Generation model closed. Load a new model." }
                check(active == null) { "Generation in progress. Finish the active collection first." }
                active = turn
                launch(dispatcher) {
                    turn.run(engine, prompt, maxNewTokens, chat)
                }
            }
            try {
                for (event in turn.events) {
                    emit(event)
                    if (event is GenerationEvent.Token) turn.demand.send(Unit)
                }
            } finally {
                turn.cancel()
                producer.cancel()
                // Keep the model busy until the owner has released the request.
                // Never join under the model lock or on a cancelled collector.
                withContext(NonCancellable) { producer.join() }
                synchronized(this@GenerationModel) { active = null }
            }
        }
    }

    /** Stop delivery immediately. Destruction runs after native generation returns. */
    @Synchronized
    override fun close() {
        if (closing) return
        closing = true
        active?.cancel()
        owner.execute {
            if (engine != 0L) generationNative.close(engine)
            closed.complete(Unit)
        }
        dispatcher.close()
    }

    suspend fun awaitClosed() = closed.await()
}

private class Turn {
    val events = Channel<GenerationEvent>(Channel.RENDEZVOUS)
    val demand = Channel<Unit>(Channel.RENDEZVOUS)
    private var request = 0L
    private var stopped = false

    @Synchronized
    fun cancel() {
        stopped = true
        if (request != 0L) generationNative.cancel(request)
        events.cancel()
        demand.cancel()
    }

    // Called synchronously on the native owner. An event cannot be followed
    // by another forward pass until downstream emit returns.
    fun receive(id: Int, bytes: ByteArray): Boolean = try {
        runBlocking {
            events.send(GenerationEvent.Token(id.toUInt(), bytes.decodeToString(throwOnInvalidSequence = true)))
            demand.receive()
        }
        true
    } catch (_: CancellationException) {
        false
    }

    suspend fun run(engine: Long, prompt: () -> String, limit: Int, chat: Boolean) {
        try {
            val input = prompt().encodeToByteArray(throwOnInvalidSequence = true)
            val handle = synchronized(this) {
                if (stopped) return
                generationNative.request(engine).also { request = it }
            }
            val result = try {
                generationNative.streamPrompt(engine, handle, input, limit, chat, this)
            } finally {
                synchronized(this) { request = 0 }
                generationNative.release(handle)
            }
            if (result == null) throw CancellationException("Generation cancelled")
            val reason = GenerationEvent.FinishReason.valueOf(result.decodeToString())
            events.send(GenerationEvent.Finished(reason))
            events.close()
        } catch (error: Throwable) {
            events.close(error)
        }
    }
}

private val generationNative get() = nativeBinding(GenerationNative)

private object GenerationNative {
    external fun previewPackage(tail: ByteArray, totalBytes: Long): LongArray
    external fun checkTextGeneration(path: ByteArray)
    external fun open(path: ByteArray): Long
    external fun request(engine: Long): Long
    external fun cancel(handle: Long)
    external fun streamPrompt(engine: Long, handle: Long, input: ByteArray, limit: Int, chat: Boolean, sink: Turn): ByteArray?
    external fun release(handle: Long)
    external fun close(engine: Long)
}
