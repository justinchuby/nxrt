package ai.nxrt

import java.io.Closeable
import kotlin.time.Duration
import kotlin.time.TimeSource
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** An inspected endpointing policy and the paired speech interface it targets. */
class UtteranceCapability internal constructor(val recognizer: String, segments: org.json.JSONObject) {
    val sampleRate = segments.getInt("sample_rate")
    val maximumSamples = segments.getInt("maximum_samples")
    private val policy = segments.toString().toByteArray()
    /** Minimum budget for both windows, or null without a matching recognizer in this inspection. */
    fun requiredSamples(descriptors: List<Model.Descriptor>): Int? {
        val profile = descriptors.singleOrNull { it.entry == recognizer && it.speech != null }?.speech ?: return null
        return if (profile.sampleRate == sampleRate) maxOf(maximumSamples, profile.windowSamples) else null
    }

    fun open(sampleRate: Int, maxSamples: Int) = Utterances(policy, sampleRate, maxSamples)
}

/** Omit entry only when inspection exposes exactly one utterance binding. */
suspend fun <T> Model.withUtterances(entry: String? = null, sampleRate: Int, maxSamples: Int,
                                     block: suspend (SpeechModel, Utterances) -> T): T {
    val candidates = descriptors.filter { it.utterances != null && (entry == null || it.entry == entry) }
    val binding = requireNotNull(candidates.singleOrNull()?.utterances) {
        if (entry == null) "Found ${candidates.size} utterance interfaces. Inspect the package and specify one supported entry."
        else "Utterance interface $entry is unavailable or ambiguous. Inspect the package and choose a supported entry."
    }
    val required = requireNotNull(binding.requiredSamples(descriptors)) {
        "Enable the paired speech recognizer ${binding.recognizer} at ${binding.sampleRate} Hz."
    }
    require(required <= maxSamples) {
        "Speech and utterance windows require $required samples. Raise maxSamples or choose a shorter window."
    }
    return binding.open(sampleRate, maxSamples).use { segmenter ->
        block(prepareSpeech(binding.recognizer), segmenter)
    }
}

/** Open a standalone policy or workflow metadata with a paired recognizer.
 * Feed contiguous mono samples in order. Drafts replace earlier audio
 * with the same start. End includes any trimmed silence. */
class Utterances(policy: ByteArray, val sampleRate: Int, private val maxSamples: Int) : Closeable {
    class Event internal constructor(
        val audio: FloatArray, val start: Long, val endExclusive: Long, val final: Boolean,
        val sampleRate: Int, internal val maxSamples: Int
    )

    private val info = LongArray(3)
    private var handle: Long
    val packetLimit: Int

    init {
        val size = IntArray(1)
        handle = nativeBinding(UtteranceNative).open(policy, sampleRate, maxSamples, size)
        packetLimit = size[0]
    }

    fun push(samples: FloatArray): Event? {
        require(samples.size in 1..packetLimit) { "Supply 1 to $packetLimit samples, or call finish." }
        return read(samples)
    }

    /** Split a capture block and await each draft or final before advancing. */
    suspend fun consume(samples: FloatArray, emit: suspend (Event) -> Unit) {
        for (i in samples.indices step packetLimit) {
            currentCoroutineContext().ensureActive()
            val end = i + minOf(packetLimit, samples.size - i)
            val packet = if (samples.size <= packetLimit) samples else samples.copyOfRange(i, end)
            push(packet)?.let { emit(it) }
        }
    }

    /** The source span includes trimmed silence. A final replaces drafts at the same start. */
    class Caption internal constructor(
        val start: Long, val endExclusive: Long, val final: Boolean,
        val window: CaptionWindow, val elapsed: Duration
    )

    /** Await each callback in order. Only normal EOF flushes the last utterance. */
    suspend fun transcribe(source: Flow<FloatArray>, speech: SpeechModel,
                           language: String? = null, mode: String? = null,
                           emit: suspend (Caption) -> Unit) {
        suspend fun decode(event: Event) {
            currentCoroutineContext().ensureActive()
            val start = TimeSource.Monotonic.markNow()
            val window = speech.caption(event, language, mode)
            currentCoroutineContext().ensureActive()
            emit(Caption(event.start, event.endExclusive, event.final, window, start.elapsedNow()))
        }
        currentCoroutineContext().ensureActive()
        source.collect {
            currentCoroutineContext().ensureActive()
            consume(it, ::decode)
        }
        currentCoroutineContext().ensureActive()
        finish()?.let { decode(it) }
    }

    fun finish(): Event? = read(null)

    @Synchronized private fun read(samples: FloatArray?): Event? {
        check(handle != 0L) { "Open a new utterance stream after close." }
        val audio = UtteranceNative.push(handle, samples, info) ?: return null
        return Event(audio, info[0], info[1], info[2] != 0L, sampleRate, maxSamples)
    }

    @Synchronized override fun close() {
        UtteranceNative.close(handle)
        handle = 0
    }
}

internal object UtteranceNative {
    external fun open(policy: ByteArray, rate: Int, limit: Int, packet: IntArray): Long
    external fun push(handle: Long, samples: FloatArray?, info: LongArray): FloatArray?
    external fun close(handle: Long)
}
