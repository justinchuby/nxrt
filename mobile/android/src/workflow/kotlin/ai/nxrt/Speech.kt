package ai.nxrt

import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.singleOrNull
import kotlinx.coroutines.flow.single
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class SpeechCapability(
    val sampleRate: Int,
    val windowSamples: Int,
    val overlapSamples: Int,
    val languages: List<String>,
    val modes: List<String>,
    val defaultMode: String
) {
    /** Use the declared window after checking it against the application budget.
     * Rust resamples only when the source and model rates differ. */
    fun options(inputSampleRate: Int) =
        SpeechOptions(inputSampleRate, windowSamples, resample = inputSampleRate != sampleRate)
}

internal fun List<Model.Descriptor>.resolveSpeech(entry: String?): SpeechCapability? =
    singleOrNull { (entry == null || it.entry == entry) && it.speech != null }?.speech

data class SpeechOptions(
    val sampleRate: Int,
    val maxWindowSamples: Int,
    val origin: Long = 0,
    val language: String? = null,
    val mode: String? = null,
    val timing: Boolean = false,
    val resample: Boolean = false,
    val queueItems: Int = 2,
    val inputBytes: Int = 1024 * 1024,
    val outputBytes: Int = 1024 * 1024
)

data class CaptionWindow(
    val transcript: String,
    val contextStart: Long,
    val coverageStart: Long,
    val endExclusive: Long,
    val sampleRate: Int,
    val stop: Stop,
    val units: List<Unit>?
) {
    enum class Stop { END, NO_SPEECH, LENGTH }
    data class Unit(val text: String, val start: Long, val endExclusive: Long)
}

data class StreamMetrics(
    val input: Queue,
    val output: Queue,
    val firstPublicationNs: Long?,
    val cancellationToOutcomeNs: Long?
) {
    data class Queue(val peakItems: Long, val peakBytes: Long, val accepted: Long, val blockedAttempts: Long)
}

/** Collect on the model's owning worker. Each collection opens a fresh run.
 * Source samples must be contiguous normalized mono PCM. Transcripts include
 * the whole context, which can overlap the preceding window.
 */
class SpeechModel internal constructor(private val live: () -> Long) {
    /** Re-decode a growing clip on its source clock. Only finals request alignment. */
    suspend fun caption(event: Utterances.Event, language: String? = null, mode: String? = null): CaptionWindow {
        val options = SpeechOptions(event.sampleRate, event.maxSamples, origin = event.start,
            language = language, mode = mode, timing = event.final, queueItems = 1,
            inputBytes = Math.multiplyExact(event.audio.size, Float.SIZE_BYTES))
        return checkNotNull(captions(flowOf(event.audio), options).singleOrNull()) {
            "Expected one caption per utterance. Check the recognizer window and segment limits."
        }
    }

    fun captions(
        source: Flow<FloatArray>, options: SpeechOptions,
        onMetrics: ((StreamMetrics) -> Unit)? = null
    ): Flow<CaptionWindow> = flow {
        val run = with(options) {
            require(origin >= 0 && sampleRate > 0 && maxWindowSamples > 0 &&
                queueItems > 0 && inputBytes > 0 && outputBytes > 0) {
                "Choose a nonnegative origin and positive sample rate and speech limits."
            }
            StreamNative.start(live(), origin, sampleRate, language?.utf8("Language"), mode?.utf8("Mode"),
                timing, resample, maxWindowSamples, queueItems, inputBytes, outputBytes)
        }
        stream(run, onMetrics, { source.sendPCM(it, options.origin) }, ::readCaption)
    }

    private fun readCaption(run: Long): CaptionWindow? {
        val lease = StreamNative.next(run)
        if (lease == 0L) return null
        if (lease == -1L) throw CancellationException("Speech recognition cancelled")
        try {
            val info = StreamNative.info(lease)
            val units = if (info[5] < 0) null else List(info[5].toInt()) { index ->
                val range = LongArray(2)
                val bytes = StreamNative.text(lease, index, range)
                CaptionWindow.Unit(bytes.decodeToString(), range[0], range[1])
            }
            return CaptionWindow(StreamNative.text(lease, -1, null).decodeToString(),
                info[0], info[1], info[2], info[3].toInt(), CaptionWindow.Stop.entries[info[4].toInt() - 1], units)
        } finally {
            StreamNative.release(lease)
        }
    }
}

/** Each input is an independent complete invocation. Collect on the model owner. */
class TensorStreamModel internal constructor(private val live: () -> Long) {
    fun map(source: Flow<Tensor>, input: String, output: String, inputBytes: Int, outputBytes: Int,
            queueItems: Int = 2, onMetrics: ((StreamMetrics) -> Unit)? = null): Flow<Tensor> = flow {
        val run = StreamNative.startMap(live(), input.utf8("Input"), output.utf8("Output"),
            queueItems, inputBytes, outputBytes)
        stream(run, onMetrics, { handle ->
            source.collect { packet ->
                if (!StreamNative.sendTensor(handle, arrayOf(packet))) throw InputClosed()
            }
        }, StreamNative::nextTensor)
    }
}

internal suspend fun <T : Any> kotlinx.coroutines.flow.FlowCollector<T>.stream(
    run: Long, onMetrics: ((StreamMetrics) -> Unit)?, produce: suspend (Long) -> Unit, read: (Long) -> T?
) {
    try {
        coroutineScope {
            // Wake both native waits even if either coroutine is blocked in JNI.
            val cancellation = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
                try { awaitCancellation() } finally { StreamNative.cancel(run) }
            }
            val reading = AtomicBoolean(true)
            val producer = launch(Dispatchers.IO) {
                try {
                    produce(run)
                    currentCoroutineContext().ensureActive()
                    StreamNative.finish(run)
                } catch (_: InputClosed) {
                    // The reader owns the terminal result.
                } catch (error: CancellationException) {
                    // A cancelled child normally leaves its parent running.
                    // Propagate source cancellation to both native waits and a
                    // suspended collector, except during reader-owned teardown.
                    if (reading.get()) this@coroutineScope.cancel(error)
                    throw error
                }
            }
            try {
                while (true) {
                    val event = withContext(Dispatchers.IO) { read(run) } ?: break
                    emit(event)
                }
            } finally {
                reading.set(false)
                StreamNative.cancel(run)
                producer.cancel()
                cancellation.cancel()
            }
        }
    } finally {
        // Keep the return to the collector non-cancellable too. A dispatcher
        // change back to a cancelled Job would discard the settled snapshot.
        withContext(NonCancellable) {
            val m = withContext(Dispatchers.IO) { StreamNative.close(run, onMetrics != null) }
            if (m != null) onMetrics?.invoke(StreamMetrics(
                StreamMetrics.Queue(m[0], m[1], m[2], m[3]),
                StreamMetrics.Queue(m[4], m[5], m[6], m[7]),
                m[8].takeIf { it >= 0 }, m[9].takeIf { it >= 0 }
            ))
        }
    }
}

private class InputClosed : Exception()

internal object StreamNative {
    external fun preparePreview(model: Long, entry: ByteArray?)
    external fun startPreview(model: Long, names: Array<ByteArray>, values: Array<Tensor>, items: Int, limit: Int,
                              queueItems: Int, queueBytes: Int): Long
    external fun previewNext(run: Long, header: LongArray): Array<Any?>?
    external fun decision(run: Long, header: LongArray): ByteArray?
    external fun cursor(run: Long, index: Int, header: LongArray): Array<ByteArray>
    external fun prepareTensor(model: Long, entry: ByteArray?, mode: Int)
    external fun startUpload(model: Long, input: ByteArray, names: Array<ByteArray>, values: Array<Tensor>,
                             outputs: Array<ByteArray>, staging: Int, items: Int, inputBytes: Int, outputBytes: Int): Long
    external fun sendChunk(run: Long, offset: Long, values: Array<Tensor>): Boolean
    external fun uploadNext(run: Long, count: Int): Array<Tensor>?
    external fun startMap(model: Long, input: ByteArray, output: ByteArray, items: Int, inputBytes: Int, outputBytes: Int): Long
    external fun sendTensor(run: Long, values: Array<Tensor>): Boolean
    external fun nextTensor(run: Long): Tensor?
    external fun startTokens(model: Long, key: ByteArray, prompt: ByteArray, sampling: ByteArray,
        renderedBytes: Int, operations: Long, tools: ByteArray?, images: Array<Tensor>?, rendering: Int, maxPrompt: Int, maxNew: Int, items: Int, output: Int): Long
    external fun prepareTransducerEntry(model: Long, key: ByteArray?)
    external fun startTransducer(model: Long, rate: Int, window: Int, gap: Int, items: Int, input: Int, output: Int): Long
    external fun startDecoder(model: Long, prompt: ByteArray, chat: Boolean, limit: Int, items: Int, output: Int): Long
    external fun nextStep(run: Long, header: LongArray): ByteArray?
    external fun prepareSpeechEntry(model: Long, key: ByteArray?)
    external fun start(model: Long, origin: Long, rate: Int, language: ByteArray?, mode: ByteArray?,
        timing: Boolean, resample: Boolean, samples: Int, items: Int, inputBytes: Int, outputBytes: Int): Long
    external fun send(run: Long, position: Long, samples: FloatArray): Boolean
    external fun finish(run: Long)
    external fun cancel(run: Long)
    external fun next(run: Long): Long
    external fun info(caption: Long): LongArray
    external fun text(caption: Long, index: Int, range: LongArray?): ByteArray
    external fun release(caption: Long)
    external fun close(run: Long, collect: Boolean): LongArray?
}

/** Offset counts elements of the flattened input, starting at zero. */
data class TensorChunk(val offset: Long, val values: Tensor)

class UploadModel internal constructor(private val live: () -> Long) {
    suspend fun upload(source: Flow<TensorChunk>, input: String, outputs: List<String>,
                       stagingBytes: Int, inputBytes: Int, outputBytes: Int, queueItems: Int = 2,
                       fixed: Map<String, Tensor> = emptyMap(),
                       onMetrics: ((StreamMetrics) -> Unit)? = null): Map<String, Tensor> {
        val keys = outputs.toList()
        val pairs = fixed.toList()
        val result = flow<Array<Tensor>> {
            val run = StreamNative.startUpload(live(), input.utf8("Input"),
                Array(pairs.size) { pairs[it].first.utf8("Fixed input") }, Array(pairs.size) { pairs[it].second },
                Array(keys.size) { keys[it].utf8("Output") }, stagingBytes, queueItems, inputBytes, outputBytes)
            stream(run, onMetrics, { handle ->
                source.collect { chunk ->
                    if (!StreamNative.sendChunk(handle, chunk.offset, arrayOf(chunk.values))) throw InputClosed()
                }
            }, { handle -> StreamNative.uploadNext(handle, keys.size) })
        }.single()
        return keys.zip(result.asList()).toMap()
    }
}

private suspend fun Flow<FloatArray>.sendPCM(run: Long, origin: Long) {
    var position = origin
    collect { pcm ->
        val end = Math.addExact(position, pcm.size.toLong())
        if (!StreamNative.send(run, position, pcm)) throw InputClosed()
        position = end
    }
}

data class TranscriptStep(val delta: String, val elapsedNs: Long, val flushing: Boolean)

class TransducerModel internal constructor(private val live: () -> Long) {
    /** Collect once per independent recording on the model owner. Append every delta in order. */
    fun steps(source: Flow<FloatArray>, sampleRate: Int, maxWindowSamples: Int, lineBreakAfter: Int = 0,
              queueItems: Int = 2, inputBytes: Int = 1024 * 1024, outputBytes: Int = 1024 * 1024,
              onMetrics: ((StreamMetrics) -> Unit)? = null): Flow<TranscriptStep> = flow {
        val run = StreamNative.startTransducer(live(), sampleRate, maxWindowSamples, lineBreakAfter,
            queueItems, inputBytes, outputBytes)
        stream(run, onMetrics, { source.sendPCM(it, 0) }) { handle ->
            readStep(handle, 1) { text, info -> TranscriptStep(text, info[1], info[2] != 0L) }
        }
    }
}

internal inline fun <T> readStep(handle: Long, operation: Long, terminal: (Long) -> T? = { null },
                                  read: (String, LongArray) -> T): T? {
    val info = LongArray(10)
    val bytes = StreamNative.nextStep(handle, info)
    if (info[0] == 3L) throw CancellationException("Text stream cancelled")
    if (info[0] == 2L) return terminal(info[9])
    if (bytes == null) return null
    check(info[3] == operation) { "Unexpected text operation. Check the native SDK version." }
    return read(bytes.decodeToString(throwOnInvalidSequence = true), info)
}

private fun startTokens(live: () -> Long, key: String, prompt: String, samplingJson: String?,
                            maxPromptTokens: Int, maxNewTokens: Int, queueItems: Int, outputBytes: Int,
                            rendering: TokenRendering = TokenRendering.IDS, chat: ChatOptions? = null): Long {
    require(samplingJson == null || samplingJson.isNotEmpty()) { "Supply a sampling JSON object." }
    return StreamNative.startTokens(live(), key.utf8("Generation key"), prompt.encodeToByteArray(throwOnInvalidSequence = true),
        samplingJson.orEmpty().encodeToByteArray(throwOnInvalidSequence = true),
        chat?.maxRenderedBytes ?: 0, chat?.maxOperations ?: 0L, chat?.toolsJson?.utf8("Chat tools"), chat?.image?.let { arrayOf(it.rgb) },
        rendering.code, maxPromptTokens, maxNewTokens, queueItems, outputBytes)
}

enum class TokenRendering(internal val code: Int) { IDS(0), GENERATED(1), WITH_PROMPT(2) }

/** Consumed counts rows fed to the program before this selection. */
data class TokenEvent(val token: Long, val consumed: Long, val stopped: Boolean,
                      /** Replacement snapshot excluding any stop ID, null for ID-only streams. */
                      val text: String?, val elapsedNs: Long, val feedbackBytes: Long, val changed: Boolean)

internal fun tokenFlow(live: () -> Long, prompt: String, key: String, maxPromptTokens: Int, maxNewTokens: Int,
                       queueItems: Int, outputBytes: Int, samplingJson: String?,
                       rendering: TokenRendering, onMetrics: ((StreamMetrics) -> Unit)?, chat: ChatOptions? = null): Flow<TokenEvent> = flow {
    val run = startTokens(live, key, prompt, samplingJson, maxPromptTokens, maxNewTokens, queueItems, outputBytes, rendering, chat)
    stream(run, onMetrics, {}) { handle ->
        readStep(handle, 3) { text, info ->
            TokenEvent(info[4], info[7], info[5] != 0L, if (rendering == TokenRendering.IDS) null else text,
                       info[1], info[8], info[6] != 0L)
        }
    }
}

/** Each collection converts one ordered mono PCM stream. Only normal EOF drains the filter. */
fun Flow<FloatArray>.resampledPCM(inputRate: Int, outputRate: Int): Flow<FloatArray> {
    require(inputRate in 8000..192000 && outputRate in 8000..192000) {
        "Choose PCM rates from 8000 to 192000 Hz."
    }
    return flow {
        val handle = if (inputRate == outputRate) 0L else nativeBinding(ResamplerNative).open(inputRate, outputRate)
        try {
            this@resampledPCM.collect { block ->
                currentCoroutineContext().ensureActive()
                if (block.isNotEmpty()) {
                    val pcm = if (handle == 0L) block else ResamplerNative.convert(handle, block)
                    if (pcm.isNotEmpty()) emit(pcm)
                }
            }
            if (handle != 0L) {
                currentCoroutineContext().ensureActive()
                val tail = ResamplerNative.convert(handle, null)
                if (tail.isNotEmpty()) emit(tail)
            }
        } finally {
            if (handle != 0L) ResamplerNative.close(handle)
        }
    }
}

internal object ResamplerNative {
    external fun open(inputRate: Int, outputRate: Int): Long
    external fun convert(handle: Long, block: FloatArray?): FloatArray
    external fun close(handle: Long)
}
