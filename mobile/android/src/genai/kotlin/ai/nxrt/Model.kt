package ai.nxrt

import java.io.Closeable
import org.json.JSONArray

/** Inspect, prepare, run and close on one worker. Each call starts with fresh state. */
class Model private constructor(private var handle: Long, val descriptorJson: String) : Closeable {
    private val owner = Thread.currentThread()

    data class Descriptor(val entry: String?, val contract: String, val version: Int,
                          val status: String, val field: String?, val reason: String?)

    val descriptors: List<Descriptor>
    /** Declaration only. Prepare to verify weights and memory. */
    val speech: SpeechCapability?

    init {
        val entries = JSONArray(descriptorJson)
        descriptors = List(entries.length()) { index ->
            val d = entries.getJSONObject(index)
            val availability = d.getJSONObject("availability")
            Descriptor(if (d.isNull("entry")) null else d.getString("entry"),
                d.getString("contract"), d.getInt("version"), availability.getString("status"),
                if (availability.has("field")) availability.getString("field") else null,
                if (availability.has("reason")) availability.getString("reason") else null)
        }
        speech = descriptors.indexOfFirst {
            it.contract == "pkg.nxrt.speech.encoder_decoder" && it.version == 1 && it.status == "needs_preparation"
        }.takeIf { it >= 0 }?.let { index ->
            val io = entries.getJSONObject(index).getJSONObject("availability").getJSONObject("io")
            fun names(key: String) = io.getJSONArray(key).let { a -> List(a.length()) { a.getString(it) } }
            SpeechCapability(io.getInt("sample_rate"), io.getInt("window_samples"), io.getInt("overlap_samples"),
                names("languages"), names("modes"), io.getString("default_mode"))
        }
    }

    companion object {
        fun inspect(path: String, maxLoadBytes: Long? = null, admission: HostAdmission? = null): Model {
            require((maxLoadBytes ?: 1) > 0) { "Choose a positive model load limit." }
            val ptr = admission.withGrant { grant ->
                nativeBinding(ModelNative).inspect(path.utf8("Package path"), maxLoadBytes ?: 0, grant)
            }
            try {
                return Model(ptr, ModelNative.descriptors(ptr).decodeToString(throwOnInvalidSequence = true))
            } catch (error: Throwable) {
                ModelNative.close(ptr)
                throw error
            }
        }
    }

    private fun live(): Long {
        check(owner === Thread.currentThread() && handle != 0L) { "Use a live model on its owner worker." }
        return handle
    }

    fun prepareSpeech(): SpeechModel {
        SpeechNative.prepare(live())
        return SpeechModel(::live)
    }

    fun prepareSynthesis() = Synthesizer(prepareTensors(contract = "pkg.nxrt.synthesis.characters"))

    fun prepareForeground() = ForegroundModel(prepareTensors(contract = "pkg.nxrt.foreground"))

    fun prepareClassifier() = ClassificationModel(prepareTensors(contract = "pkg.nxrt.classification"))

    fun prepareTensors(entry: String? = null, contract: String = "nxrt.tensor", version: Int = 1): TensorModel {
        require(version > 0 && contract.isNotEmpty()) { "Provide a contract ID and positive version." }
        ModelNative.prepare(live(), entry?.utf8("Workflow entry"), contract.utf8("Contract"), version)
        return TensorModel(::live)
    }

    override fun close() {
        if (handle != 0L) {
            ModelNative.close(live())
            handle = 0
        }
    }
}

/** Valid for the lifetime of the inspected Model. */
class TensorModel internal constructor(private val live: () -> Long) {
    fun run(inputs: Map<String, Tensor>, outputs: List<String>): Map<String, Tensor> {
        val pairs = inputs.toList()
        val names = outputs.toList()
        val results = ModelNative.run(live(), Array(pairs.size) { pairs[it].first.utf8("Input name") },
            Array(pairs.size) { pairs[it].second }, Array(names.size) { names[it].utf8("Output name") })
        return names.zip(results).toMap()
    }
}

private object ModelNative {
    external fun inspect(path: ByteArray, limit: Long, host: Long): Long
    external fun descriptors(handle: Long): ByteArray
    external fun prepare(handle: Long, entry: ByteArray?, contract: ByteArray, version: Int)
    external fun run(handle: Long, names: Array<ByteArray>, values: Array<Tensor>, outputs: Array<ByteArray>): Array<Tensor>
    external fun close(handle: Long)
}

/** Class indices in descending score order with aligned probabilities. */
class Classification internal constructor(val indices: LongArray, val probabilities: FloatArray)

class ClassificationModel internal constructor(private val tensors: TensorModel) {
    fun classify(input: Tensor): Classification {
        val result = tensors.run(mapOf("input" to input), listOf("indices", "probabilities"))
        val indices = result.getValue("indices").toLongArray()
        val probabilities = result.getValue("probabilities").toFloatArray()
        check(indices.isNotEmpty() && indices.size == probabilities.size) {
            "Incomplete classification ranking. Check the native SDK version."
        }
        return Classification(indices, probabilities)
    }
}

/** Maps an RGB8 canvas to one aligned plane of foreground probabilities. */
class ForegroundModel internal constructor(private val tensors: TensorModel) {
    fun segment(rgb: Tensor) = tensors.run(mapOf("rgb" to rgb), listOf("mask")).getValue("mask")
}

/** One complete mono float32 prediction at its source sample rate. */
class Waveform internal constructor(val samples: Tensor, val sampleRate: Int)

class Synthesizer internal constructor(private val tensors: TensorModel) {
    fun synthesize(text: String): Waveform {
        val bytes = text.encodeToByteArray(throwOnInvalidSequence = true)
        val input = Tensor(2, longArrayOf(bytes.size.toLong()), bytes)
        val result = tensors.run(mapOf("text" to input), listOf("samples", "sample_rate"))
        val rate = result.getValue("sample_rate").toLongArray().single()
        check(rate in 1..Int.MAX_VALUE.toLong()) { "Unsupported waveform sample rate." }
        return Waveform(result.getValue("samples"), rate.toInt())
    }
}
