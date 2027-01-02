package ai.nxrt

import java.io.Closeable
import java.io.File
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/** Directory claims only. Load the verified package before trusting its contents. */
class PackagePreview private constructor(
    val entries: Long, val declaredBytes: ULong, val hasManifest: Boolean, val metadataDocuments: Long
) {
    companion object {
        fun fromTail(tail: ByteArray, totalBytes: Long): PackagePreview {
            require(tail.size in 1..262144 && totalBytes >= tail.size) { "Invalid package preview size" }
            val raw = nativeBinding(ModelNative).previewPackage(tail, totalBytes)
            return PackagePreview(raw[0], raw[1].toULong(), raw[2] != 0L, raw[3])
        }
    }
}

/** Inspect, prepare, run and close on one worker. Each call starts with fresh state. */
class Model private constructor(private var handle: Long, val descriptorJson: String,
                                private val decoder: DecoderOwner? = null) : Closeable {
    private val owner = Thread.currentThread()

    data class Execution(val provider: String, val device: String, val fallback: String?, val exclusion: String?,
                         val binaryLimitBytes: Long, val workflowIOBytes: Long?, val estimateSource: String)

    sealed interface Dimension {
        data class Fixed(val size: Long) : Dimension
        data class Symbol(val name: String) : Dimension
        data object Any : Dimension
    }

    /** Only inputs declare whether a caller must supply a value. */
    data class Port(val dtype: String, val shape: List<Dimension>, val required: Boolean?)
    data class TensorPorts(val inputs: Map<String, Port>, val outputs: Map<String, Port>)

    private fun ports(entries: JSONObject): Map<String, Port> = entries.keys().asSequence().associateWith { key ->
        port(entries.getJSONObject(key), key)
    }

    private fun port(port: JSONObject, key: String): Port {
        val shape = port.getJSONArray("shape")
        val dimensions = List(shape.length()) { i ->
            when (val dim = shape.get(i)) {
                is Int -> Dimension.Fixed(dim.toLong())
                is Long -> Dimension.Fixed(dim)
                "Any" -> Dimension.Any
                is String -> Dimension.Symbol(dim)
                else -> throw org.json.JSONException("Expected a fixed or symbolic dimension at $key.shape[$i]")
            }
        }
        return Port(port.getString("dtype"), dimensions, if (port.has("required")) port.getBoolean("required") else null)
    }

    data class GenerationView(val status: String, val reason: String?, val maxRows: Long?,
                              val vocabSize: Long?, val inputRows: Long?, val stopIds: List<Long>?, val chat: Boolean?,
                              val feedbackBytesPerRow: Long? = null, val rgb: String? = null)

    private fun generation(views: JSONObject): Map<String, GenerationView> =
        views.keys().asSequence().associateWith { key ->
            val view = views.getJSONObject(key)
            val ids = view.optJSONArray("stop_ids")
            fun count(field: String) = if (view.isNull(field)) null else view.getLong(field)
            GenerationView(view.getString("status"), if (view.isNull("reason")) null else view.getString("reason"),
                count("max_rows"), count("vocab_size"), count("input_rows"),
                ids?.let { List(it.length()) { i -> it.getLong(i) } },
                if (view.isNull("chat")) null else view.getBoolean("chat"), count("feedback_bytes_per_row"),
                if (view.isNull("rgb")) null else view.getString("rgb"))
        }

    /** Interfaces accepting source RGB with package-defined geometry. */
    enum class ImageTask { CLASSIFICATION, FOREGROUND, SEMANTIC_SEGMENTATION, PROMPTABLE_SEGMENTATION }
    data class VideoCaptionCapability(val rgb: Port, val source: String, val target: String, val maxTextBytes: Long)
    data class PromptableCapability(val rgb: Port, val edits: List<String>, val pointCounts: Map<String, Dimension>)
    data class SemanticCapability(val rgb: Port, val classes: Port, val labels: List<String>, val ignoreIndex: Long?)

    /** Character rules are descriptive. The runtime validates and encodes text. */
    data class SynthesisCapability(val alphabet: String, val separators: String, val lowercaseAscii: Boolean,
                                   val maxUtf8Bytes: Long, val sampleRate: Long)

    data class EntailmentCapability(val maxUtf8Bytes: Long, val maxTokens: Long)

    /** The output is a tensor. Its shape alone does not specify a media format. */
    data class SeededNormalCapability(val noise: Port, val sample: Port) {
        companion object { val validSeeds = 1L..2_147_483_646L }
    }

    /** One complete PCM clip per call. The model does not retain a streaming prefix. */
    data class CTCCapability(val sampleRate: Long, val maxSamples: Long)

    data class Descriptor(val entry: String?, val contract: String, val version: Int,
                          val status: String, val field: String?, val reason: String?, val execution: Execution,
                          val tensors: TensorPorts?, val generation: Map<String, GenerationView>,
                          val imageTask: ImageTask? = null, val synthesis: SynthesisCapability? = null,
                          val entailment: EntailmentCapability? = null,
                          val seededNormal: SeededNormalCapability? = null,
                          val ctc: CTCCapability? = null,
                          val transducer: TransducerCapability? = null, val speech: SpeechCapability? = null,
                          val utterances: UtteranceCapability? = null, val hasClassLabels: Boolean = false,
                          val semantic: SemanticCapability? = null, val promptable: PromptableCapability? = null,
                          val videoCaption: VideoCaptionCapability? = null)

    /** A declared interface and its owning program. Preparation still validates the assets. */
    data class GenerationChoice(val program: String?, val name: String, val chat: Boolean, val maxRows: Long,
                                val feedbackBytesPerRow: Long? = null, val rgb: String? = null) {
        data class Budget(val prompt: Int, val output: Int)

        /** Reserve at least one prompt token. The final sampled token is never fed back. */
        fun budget(requestedOutput: Int): Budget {
            require(requestedOutput > 0 && maxRows > 0)
            val output = minOf(requestedOutput.toLong(), maxRows).toInt()
            return Budget((maxRows - output + 1).coerceAtMost(Int.MAX_VALUE.toLong()).toInt(), output)
        }

        /** One logical copy of the feedback tensors. This does not predict peak memory. */
        fun feedbackBytes(consumedRows: Long): Long? {
            val stride = feedbackBytesPerRow ?: return null
            if (stride < 0 || consumedRows !in 0L..maxRows) return null
            if (stride > 0 && consumedRows > Long.MAX_VALUE / stride) return null
            return stride * consumedRows
        }
    }

    val generationChoices: List<GenerationChoice> get() = workflowReport.generationChoices

    /** Declaration-time evidence. This snapshot outlives the inspected model. */
    class WorkflowReport internal constructor(val descriptors: List<Descriptor>) {
        /** Named views available under the inspected driver and placement policy. */
        val generationChoices: List<GenerationChoice> get() = descriptors.flatMap { descriptor ->
            if (descriptor.execution.exclusion != null || descriptor.contract != "nxrt.tensor" || descriptor.tensors == null) emptyList()
            else descriptor.generation.toSortedMap().mapNotNull { (name, view) ->
                val rows = view.maxRows ?: return@mapNotNull null
                if (view.status == "needs_preparation" && rows > 0)
                    GenerationChoice(descriptor.entry, name, view.chat == true, rows, view.feedbackBytesPerRow, view.rgb)
                else null
            }
        }

        /** Entries with SDK input descriptions. Preparation can still fail. */
        val inputInterfaces: List<Descriptor> get() = descriptors.filter {
            it.videoCaption != null || it.tensors != null || it.imageTask != null || it.synthesis != null ||
                it.entailment != null || it.seededNormal != null || it.ctc != null ||
                it.transducer != null || it.speech != null || it.utterances != null
        }

        val summary: String get() = descriptors.joinToString("\n\n") { item ->
            val execution = item.execution
            val lines = mutableListOf("${item.entry ?: "Default"} · ${item.contract} v${item.version}")
            if (item.status == "needs_preparation" && execution.exclusion == null) {
                lines += "Planned · ${execution.provider} · ${execution.device} · execution untested"
                execution.fallback?.let { lines += "Fallback · $it" }
            } else {
                val reason = item.reason ?: execution.exclusion ?: item.status
                lines += "Unavailable · " + listOfNotNull(item.field, reason).joinToString(" · ")
            }
            val size = execution.workflowIOBytes?.let { "$it B" } ?: "unknown"
            lines += "Declared I/O · $size · excludes weights, state and scratch"
            for ((name, view) in item.generation.toSortedMap()) {
                view.reason?.let { lines += "$name · $it" }
            }
            lines.joinToString("\n")
        }
    }

    val workflowReport: WorkflowReport get() = WorkflowReport(descriptors)
    val descriptors: List<Descriptor>
    /** Declaration only. Prepare to verify weights and memory. */
    val speech: SpeechCapability? get() = speechCapability(null)

    /** Returns exactly one available profile. A missing explicit entry never falls back. */
    fun speechCapability(entry: String?): SpeechCapability? = descriptors.resolveSpeech(entry)

    data class TransducerCapability(val sampleRate: Int, val hop: Int, val window: Int, val flush: Int)
    val transducer: TransducerCapability? get() = transducerCapability()

    /** Resolve exactly one live caption interface across both streaming contracts.
     * Pass its entry when preparing the transducer or paired utterances. */
    fun captionInterface(entry: String? = null): Descriptor? = descriptors.singleOrNull {
        (entry == null || it.entry == entry) && (it.transducer != null || it.utterances != null)
    }

    /** Resolve one available transducer before loading weights. An explicit key never falls back. */
    fun transducerCapability(entry: String? = null): TransducerCapability? =
        descriptors.singleOrNull { (entry == null || it.entry == entry) && it.transducer != null }?.transducer

    init {
        val entries = JSONArray(descriptorJson)
        descriptors = List(entries.length()) { index ->
            val d = entries.getJSONObject(index)
            val availability = d.getJSONObject("availability")
            val e = d.getJSONObject("execution")
            val execution = Execution(e.getString("provider"), e.getString("device"),
                if (e.isNull("fallback")) null else e.getString("fallback"),
                if (e.isNull("exclusion")) null else e.getString("exclusion"),
                e.getLong("binary_limit_bytes"), if (e.isNull("workflow_io_bytes")) null else e.getLong("workflow_io_bytes"),
                e.getString("estimate_source"))
            val contract = d.getString("contract")
            val version = d.getInt("version")
            val status = availability.getString("status")
            val tensors = if ((contract == "nxrt.tensor" || contract == "nxrt.projection") &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                TensorPorts(ports(io.getJSONObject("inputs")), ports(io.getJSONObject("outputs")))
            } else null
            val semantic = if (contract == "pkg.nxrt.semantic_segmentation" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                val labels = io.getJSONArray("labels")
                SemanticCapability(port(io.getJSONObject("rgb"), "rgb"), port(io.getJSONObject("classes"), "classes"),
                    List(labels.length()) { labels.getString(it) },
                    if (io.isNull("ignore_index")) null else io.getLong("ignore_index"))
            } else null
            val videoCaption = if (contract == "pkg.nxrt.video_caption" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                val languages = io.getJSONObject("languages")
                VideoCaptionCapability(port(io.getJSONObject("rgb"), "rgb"), languages.getString("source"),
                    languages.getString("target"), io.getLong("max_text_bytes"))
            } else null
            val promptable = if (contract == "pkg.nxrt.promptable_segmentation" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                val edits = io.getJSONArray("edits")
                val counts = io.getJSONObject("point_counts")
                PromptableCapability(port(io.getJSONObject("rgb"), "rgb"), List(edits.length()) { edits.getString(it) },
                    counts.keys().asSequence().associateWith { key ->
                        when (val dim = counts.get(key)) {
                            is Number -> Dimension.Fixed(dim.toLong())
                            is String -> Dimension.Symbol(dim)
                            else -> throw org.json.JSONException("Expected point count or symbol for $key")
                        }
                    })
            } else null
            val imageTask = if (version == 1 && status == "needs_preparation") {
                val io = availability.optJSONObject("io")
                when {
                    contract == "pkg.nxrt.classification" && io != null &&
                        !io.isNull("canvas") -> ImageTask.CLASSIFICATION
                    promptable != null -> ImageTask.PROMPTABLE_SEGMENTATION
                    semantic != null -> ImageTask.SEMANTIC_SEGMENTATION
                    contract == "pkg.nxrt.foreground" && io != null &&
                        !io.isNull("geometry") -> ImageTask.FOREGROUND
                    else -> null
                }
            } else null
            val seededNormal = if (contract == "pkg.nxrt.seeded_normal" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                SeededNormalCapability(port(io.getJSONObject("noise"), "noise"), port(io.getJSONObject("sample"), "sample"))
            } else null
            val utterances = if (contract == "pkg.nxrt.speech.utterances" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                UtteranceCapability(io.getString("recognizer"), io.getJSONObject("segments"))
            } else null
            val speechView = if (contract == "pkg.nxrt.speech.encoder_decoder" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                fun names(key: String) = io.getJSONArray(key).let { a -> List(a.length()) { a.getString(it) } }
                SpeechCapability(io.getInt("sample_rate"), io.getInt("window_samples"), io.getInt("overlap_samples"),
                    names("languages"), names("modes"), io.getString("default_mode"))
            } else null
            val transducerView = if (contract == "pkg.nxrt.speech.transducer" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                TransducerCapability(io.getInt("sample_rate"), io.getInt("hop"), io.getInt("window"), io.getInt("flush"))
            } else null
            val ctc = if (contract == "pkg.nxrt.speech.ctc" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                CTCCapability(io.getLong("sample_rate"), io.getLong("max_samples"))
            } else null
            val entailment = if (contract == "pkg.nxrt.text.entailment" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                EntailmentCapability(io.getLong("max_utf8_bytes"), io.getLong("max_tokens"))
            } else null
            val synthesis = if (contract == "pkg.nxrt.synthesis.characters" &&
                version == 1 && status == "needs_preparation") {
                val io = availability.getJSONObject("io")
                SynthesisCapability(io.getString("alphabet"), io.getString("separators"),
                    io.getBoolean("lowercase_ascii"), io.getLong("max_utf8_bytes"), io.getLong("sample_rate"))
            } else null
            Descriptor(if (d.isNull("entry")) null else d.getString("entry"),
                contract, version, status,
                if (availability.has("field")) availability.getString("field") else null,
                if (availability.has("reason")) availability.getString("reason") else null, execution, tensors,
                d.optJSONObject("generation")?.let(::generation).orEmpty(), imageTask, synthesis, entailment, seededNormal, ctc, transducerView, speechView, utterances,
                semantic = semantic, promptable = promptable, videoCaption = videoCaption,
                hasClassLabels = contract == "pkg.nxrt.classification" && version == 1 && status == "needs_preparation" &&
                    availability.optJSONObject("io")?.isNull("labels") == false)
        }
    }

    companion object {
        /** Checks the default text generation entry without binding sessions or testing device support. */
        suspend fun checkTextGeneration(file: File) = withContext(kotlinx.coroutines.Dispatchers.IO) {
            nativeBinding(ModelNative).checkTextGeneration(file.absolutePath.utf8("Model path"))
        }

        /**
         * Inspect, prepare, collect streams and close on a dedicated worker, including cancellation.
         * Keep model calls in this block on its dispatcher. Only pass detached values to the UI.
         */
        suspend fun <T> withInspected(path: String, maxLoadBytes: Long? = null, admission: ConcurrencyLimiter? = null,
                                      placement: PlacementPolicy = PlacementPolicy.Automatic,
                                      disabledDrivers: Set<String> = emptySet(), block: suspend (Model) -> T): T =
            workflowExecutor().asCoroutineDispatcher().use { worker ->
                withContext(worker) {
                    inspect(path, maxLoadBytes, admission, placement, disabledDrivers).use { model ->
                        ensureActive()
                        block(model)
                    }
                }
            }

        fun inspect(path: String, maxLoadBytes: Long? = null, admission: ConcurrencyLimiter? = null,
                    placement: PlacementPolicy = PlacementPolicy.Automatic,
                    disabledDrivers: Set<String> = emptySet()): Model {
            require((maxLoadBytes ?: 1) > 0) { "Choose a positive model load limit." }
            val ptr = admission.withGrant { grant ->
                nativeBinding(ModelNative).inspect(path.utf8("Package path"), maxLoadBytes ?: 0, grant,
                    placement.target?.encodeToByteArray(), placement is PlacementPolicy.Prefer,
                    disabledDrivers.map { it.utf8("Driver contract") }.toTypedArray())
            }
            return describe(ptr)
        }

        /**
         * Open a local decoder directory or the default generation entry on a private worker.
         * For V3, use a named token stream if multiple generation views are available.
         */
        suspend fun openDecoder(file: File): Model {
            val path = file.absolutePath.utf8("Model path")
            val owner = DecoderOwner()
            var opened: Model? = null
            try {
                return withContext(owner.dispatcher) {
                    describe(nativeBinding(ModelNative).openDecoder(path), owner).also { opened = it }
                }
            } catch (error: Throwable) {
                owner.close { opened?.releaseHandle() }
                withContext(NonCancellable) { owner.awaitClosed() }
                throw error
            }
        }

        suspend fun <T> withDecoder(file: File, block: suspend (Model) -> T): T {
            val model = openDecoder(file)
            try {
                return block(model)
            } finally {
                model.close()
                withContext(NonCancellable) { model.awaitClosed() }
            }
        }

        private fun describe(ptr: Long, decoder: DecoderOwner? = null): Model {
            try {
                return Model(ptr, ModelNative.descriptors(ptr).decodeToString(throwOnInvalidSequence = true), decoder)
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

    fun preparePreview(entry: String? = null): PreviewModel {
        StreamNative.preparePreview(live(), entry?.utf8("Entry"))
        return PreviewModel(::live)
    }

    fun prepareUpload(entry: String? = null): UploadModel {
        StreamNative.prepareTensor(live(), entry?.utf8("Entry"), 2)
        return UploadModel(::live)
    }

    fun prepareTensorStream(entry: String? = null): TensorStreamModel {
        StreamNative.prepareTensor(live(), entry?.utf8("Entry"), 1)
        return TensorStreamModel(::live)
    }

    fun prepareTransducer(entry: String? = null): TransducerModel {
        StreamNative.prepareTransducerEntry(live(), entry?.utf8("Transducer entry"))
        return TransducerModel(::live)
    }

    fun prepareSpeech(entry: String? = null): SpeechModel {
        StreamNative.prepareSpeechEntry(live(), entry?.utf8("Speech entry"))
        return SpeechModel(::live)
    }

    fun preparePublications(entry: String? = null): PublicationModel {
        ModelNative.prepare(live(), entry?.utf8("Workflow entry"), "nxrt.publications".utf8("Contract"), 1)
        return PublicationModel(::live)
    }

    fun prepareEntailment(entry: String? = null) = EntailmentModel(prepareTensors(entry = entry, contract = "pkg.nxrt.text.entailment"))

    fun prepareCTC(entry: String? = null) = CTCModel(prepareTensors(entry = entry, contract = "pkg.nxrt.speech.ctc"))

    fun prepareSynthesis(entry: String? = null) = Synthesizer(prepareTensors(entry = entry, contract = "pkg.nxrt.synthesis.characters"))

    fun prepareVideoCaption(entry: String? = null): VideoCaptionModel {
        val choice = requireNotNull(descriptors.singleOrNull {
            it.videoCaption != null && (entry == null || it.entry == entry)
        }) { "Select one available video caption interface." }
        return VideoCaptionModel(prepareTensors(choice.entry, choice.contract), checkNotNull(choice.videoCaption))
    }

    fun preparePromptableSegmentation(entry: String? = null): PromptableSegmentationModel {
        val choice = requireNotNull(descriptors.singleOrNull {
            it.promptable != null && (entry == null || it.entry == entry)
        }) { "Select one available promptable segmentation interface." }
        return PromptableSegmentationModel(prepareTensors(choice.entry, choice.contract), checkNotNull(choice.promptable))
    }

    fun prepareSemanticSegmentation(entry: String? = null): SemanticSegmentationModel {
        val choice = requireNotNull(descriptors.singleOrNull {
            it.semantic != null && (entry == null || it.entry == entry)
        }) { "Select one available semantic segmentation interface." }
        return SemanticSegmentationModel(prepareTensors(choice.entry, choice.contract), checkNotNull(choice.semantic))
    }

    fun prepareForeground(entry: String? = null) = ForegroundModel(prepareTensors(entry = entry, contract = "pkg.nxrt.foreground"))

    fun prepareSeededNormal(entry: String? = null) = SeededNormalModel(prepareTensors(entry = entry, contract = "pkg.nxrt.seeded_normal"))

    fun prepareClassifier(entry: String? = null): ClassificationModel {
        val tensors = prepareTensors(entry = entry, contract = "pkg.nxrt.classification")
        return ClassificationModel(tensors, descriptors.any { (entry == null || it.entry == entry) && it.hasClassLabels })
    }

    /** Revalidate a detached choice against this inspection before preparing its owner. */
    fun prepareGeneration(choice: GenerationChoice): GenerationModel {
        require(choice in generationChoices) {
            "Generation interface unavailable or changed. Inspect the model again and select an available interface."
        }
        return GenerationModel(prepareTensors(entry = choice.program), choice)
    }

    fun prepareTensors(entry: String? = null, contract: String = "nxrt.tensor", version: Int = 1): TensorModel {
        require(version > 0 && contract.isNotEmpty()) { "Provide a contract ID and positive version." }
        ModelNative.prepare(live(), entry?.utf8("Workflow entry"), contract.utf8("Contract"), version)
        return TensorModel(::live)
    }

    /** Each collection starts an independent turn on the same decoder. */
    fun generate(prompt: String, maxNewTokens: Int = 128, queueItems: Int = 1, outputBytes: Int = 1 shl 20,
                 onMetrics: ((StreamMetrics) -> Unit)? = null): Flow<GenerationEvent> =
        checkNotNull(decoder) { "Open a decoder first" }.events(::live, prompt, false, maxNewTokens, queueItems, outputBytes, onMetrics)

    /** Snapshot the complete message history for the package template. */
    fun chat(messages: List<ChatMessage>, maxNewTokens: Int = 128, queueItems: Int = 1, outputBytes: Int = 1 shl 20,
             onMetrics: ((StreamMetrics) -> Unit)? = null): Flow<GenerationEvent> =
        checkNotNull(decoder) { "Open a decoder first" }.events(::live, messages.messagesJson(), true, maxNewTokens, queueItems, outputBytes, onMetrics)

    override fun close() {
        if (decoder == null) releaseHandle() else decoder.close(::releaseHandle)
    }

    suspend fun awaitClosed() {
        if (decoder == null) check(handle == 0L) { "Close the inspected model first" }
        else decoder.awaitClosed()
    }

    private fun releaseHandle() {
        if (handle != 0L) {
            ModelNative.close(live())
            handle = 0
        }
    }
}

/** A text turn in a complete conversation supplied to a package template. */
data class ChatMessage(val role: Role, val content: String) {
    enum class Role(internal val wire: String) { SYSTEM("system"), USER("user"), ASSISTANT("assistant") }
}

internal fun List<ChatMessage>.messagesJson(image: ChatOptions.Image? = null): String {
    require(image == null || getOrNull(image.messageIndex)?.role == ChatMessage.Role.USER) {
        "Attach the image to a user message in this conversation."
    }
    val array = JSONArray()
    for ((index, message) in withIndex()) {
        val content = if (image?.messageIndex == index) JSONArray()
            .put(JSONObject().put("type", "image"))
            .put(JSONObject().put("type", "text").put("text", message.content))
        else message.content
        array.put(JSONObject().put("role", message.role.wire).put("content", content))
    }
    return array.toString()
}

data class ChatOptions(val maxRenderedBytes: Int, val maxOperations: Long, val toolsJson: String? = null,
                       val image: Image? = null) {
    /** Attach oriented RGB before the text of a zero-based user message. */
    data class Image(val messageIndex: Int, val rgb: Tensor)

    init {
        require(maxRenderedBytes > 0 && maxOperations > 0) { "Choose positive chat byte and operation limits." }
    }
}

/** A generation interface bound to its prepared program. Each collection starts fresh. */
class GenerationModel internal constructor(private val tensors: TensorModel, val choice: Model.GenerationChoice) {
    sealed interface Input {
        data class Text(val text: String) : Input
        data class Chat(val messages: List<ChatMessage>, val options: ChatOptions) : Input
    }

    /** Reserve context for the requested output before Rust encodes the prompt. */
    fun generate(input: Input, maxNewTokens: Int, maxPromptTokens: Int = Int.MAX_VALUE,
                 samplingJson: String? = null, queueItems: Int = 2, outputBytes: Int = 4096,
                 rendering: TokenRendering = TokenRendering.GENERATED,
                 onMetrics: ((StreamMetrics) -> Unit)? = null): Flow<TokenEvent> {
        require(maxPromptTokens > 0 && maxNewTokens.toLong() in 1L..choice.maxRows) {
            "Use a positive prompt limit and request 1–${choice.maxRows} new tokens."
        }
        val prompt = minOf(maxPromptTokens, choice.budget(maxNewTokens).prompt)
        return when (input) {
            is Input.Text -> tensors.tokens(input.text, choice.name, prompt, maxNewTokens,
                queueItems, outputBytes, samplingJson, rendering, onMetrics)
            is Input.Chat -> {
                require(choice.chat) { "Select a chat interface or supply plain text." }
                tensors.chat(input.messages, choice.name, input.options, prompt, maxNewTokens,
                    queueItems, outputBytes, samplingJson, rendering, onMetrics)
            }
        }
    }
}

/** Valid for the lifetime of the inspected Model. */
class TensorModel internal constructor(private val live: () -> Long) {
    /** Select a generation view on the prepared logits program. Each collection starts fresh. */
    fun tokens(prompt: String, interfaceName: String, maxPromptTokens: Int, maxNewTokens: Int,
               queueItems: Int = 2, outputBytes: Int = 4096, samplingJson: String? = null,
               rendering: TokenRendering = TokenRendering.IDS, onMetrics: ((StreamMetrics) -> Unit)? = null): kotlinx.coroutines.flow.Flow<TokenEvent> =
        tokenFlow(live, prompt, interfaceName, maxPromptTokens, maxNewTokens, queueItems, outputBytes,
            samplingJson, rendering, onMetrics)

    /** Render the supplied history with the package template on the same prepared owner. */
    fun chat(messages: List<ChatMessage>, interfaceName: String, options: ChatOptions,
             maxPromptTokens: Int, maxNewTokens: Int, queueItems: Int = 2, outputBytes: Int = 4096,
             samplingJson: String? = null, rendering: TokenRendering = TokenRendering.GENERATED,
             onMetrics: ((StreamMetrics) -> Unit)? = null): kotlinx.coroutines.flow.Flow<TokenEvent> =
        tokenFlow(live, messages.messagesJson(options.image), interfaceName, maxPromptTokens, maxNewTokens,
            queueItems, outputBytes, samplingJson, rendering, onMetrics, options)

    /** Select a direct projection of this program for one call, or use its prepared ports. */
    fun run(inputs: Map<String, Tensor>, outputs: List<String>, projection: String? = null): Map<String, Tensor> {
        val pairs = inputs.toList()
        val names = outputs.toList()
        val results = ModelNative.run(live(), projection?.utf8("Projection key"), Array(pairs.size) { pairs[it].first.utf8("Input name") },
            Array(pairs.size) { pairs[it].second }, Array(names.size) { names[it].utf8("Output name") })
        return names.zip(results).toMap()
    }
}

private object ModelNative {
    external fun openDecoder(path: ByteArray): Long
    external fun previewPackage(tail: ByteArray, totalBytes: Long): LongArray
    external fun checkTextGeneration(path: ByteArray)
    external fun inspect(path: ByteArray, limit: Long, host: Long, device: ByteArray?, fallback: Boolean, disabledDrivers: Array<ByteArray>): Long
    external fun descriptors(handle: Long): ByteArray
    external fun prepare(handle: Long, entry: ByteArray?, contract: ByteArray, version: Int)
    external fun run(handle: Long, projection: ByteArray?, names: Array<ByteArray>, values: Array<Tensor>, outputs: Array<ByteArray>): Array<Tensor>
    external fun publish(handle: Long, names: Array<ByteArray>, values: Array<Tensor>, items: Int, bytes: Int): Long
    external fun next(journal: Long, header: LongArray): Array<Any?>?
    external fun releaseJournal(journal: Long)
    external fun close(handle: Long)
}

/** Class indices in descending score order with aligned probabilities. */
class Classification internal constructor(val indices: LongArray, val probabilities: FloatArray)

class ClassifiedImage internal constructor(val canvas: Tensor, val labels: List<String>, val ranking: Classification)

class SeededNormalModel internal constructor(private val tensors: TensorModel) {
    /** Replay a sample using a seed in 1..2147483646. */
    fun sample(seed: Long): Tensor {
        val input = Tensor.longs(longArrayOf(1), longArrayOf(seed))
        return tensors.run(mapOf("seed" to input), listOf("sample")).getValue("sample")
    }
}

class ClassificationModel internal constructor(private val tensors: TensorModel, private val labeled: Boolean) {
    /** Classify packed sRGB8 [1,H,W,3]. Labels are empty when the interface omits them. */
    fun classifyImage(rgb: Tensor): ClassifiedImage {
        val outputs = mutableListOf("indices", "probabilities", "canvas")
        if (labeled) outputs.add("labels")
        val result = tensors.run(mapOf("input" to rgb), outputs)
        val ranking = decodeRanking(result)
        if (!labeled) return ClassifiedImage(result.getValue("canvas"), emptyList(), ranking)
        val names = result.getValue("labels").data.decodeToString(throwOnInvalidSequence = true).split('\n')
        check(names.size == ranking.indices.size) { "Expected one label per ranked class." }
        return ClassifiedImage(result.getValue("canvas"), names, ranking)
    }

    fun classify(input: Tensor): Classification {
        val result = tensors.run(mapOf("input" to input), listOf("indices", "probabilities"))
        return decodeRanking(result)
    }
}

private fun decodeRanking(result: Map<String, Tensor>): Classification {
    val indices = result.getValue("indices").toLongArray()
    val probabilities = result.getValue("probabilities").toFloatArray()
    check(indices.isNotEmpty() && indices.size == probabilities.size) {
        "Incomplete classification ranking. Check the native SDK version."
    }
    return Classification(indices, probabilities)
}

/** Maps an RGB8 canvas to one aligned plane of foreground probabilities. */
class AlignedMask internal constructor(val canvas: Tensor, val mask: Tensor)

/** Draft replaces the pending subtitle. Commit publishes one immutable sentence. */
sealed interface CaptionUpdate {
    data object Idle : CaptionUpdate
    data object Retract : CaptionUpdate
    data class Draft(val startUs: Long, val endUs: Long, val text: String) : CaptionUpdate
    data class Commit(val startUs: Long, val endUs: Long, val text: String) : CaptionUpdate
}

/** Push one sequence in capture order on the inspected model worker. */
class VideoCaptionModel internal constructor(private val tensors: TensorModel, val capability: Model.VideoCaptionCapability) {
    /** Supply upright, unmirrored RGB8 [1,H,W,3] and monotonic capture microseconds. */
    fun push(rgb: Tensor, captureUs: Long, finalFrame: Boolean = false): CaptionUpdate {
        val clock = Tensor.longs(longArrayOf(2), longArrayOf(captureUs, if (finalFrame) 1L else 0L))
        val result = tensors.run(mapOf("rgb" to rgb, "clock" to clock), listOf("event", "text"))
        val event = result.getValue("event").toLongArray()
        val buffer = result.getValue("text")
        check(event.size == 4 && buffer.dtype == 2 && event[3] in 0..buffer.data.size.toLong()) {
            "Invalid video caption payload. Check the native SDK version."
        }
        val text = buffer.data.decodeToString(endIndex = event[3].toInt(), throwOnInvalidSequence = true)
        return when (event[0]) {
            0L -> CaptionUpdate.Idle
            1L -> CaptionUpdate.Draft(event[1], event[2], text)
            2L -> CaptionUpdate.Commit(event[1], event[2], text)
            3L -> CaptionUpdate.Retract
            else -> error("Unknown video caption event. Check the native SDK version.")
        }
    }
}

/** Keep this handle and its images on the inspected model worker. Closing the owner releases all features. */
class PromptableSegmentationModel internal constructor(private val tensors: TensorModel, val capability: Model.PromptableCapability) {
    fun encode(rgb: Tensor): PromptImage {
        val result = tensors.run(mapOf("rgb" to rgb), listOf("revision"))
        return PromptImage(tensors, result.getValue("revision"), null)
    }
}

/** Use the returned image for the next edit. Older revisions become stale. */
class PromptImage internal constructor(private val tensors: TensorModel, private val revision: Tensor,
                                       /** Source-aligned float32 [1,H,W] probabilities after an edit. */
                                       val mask: Tensor?) {
    data class Point(val x: Float, val y: Float, val include: Boolean)
    data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float)

    /** Coordinates use the oriented photo edges in [0,1]. Supply the complete prompt. */
    fun edit(points: List<Point> = emptyList(), box: Box? = null, refine: Boolean = false): PromptImage {
        val inputs = mutableMapOf((if (refine) "previous" else "revision") to revision)
        if (points.isNotEmpty()) {
            val n = points.size.toLong()
            inputs["points"] = Tensor.floats(longArrayOf(n, 2), FloatArray(points.size * 2) {
                if (it % 2 == 0) points[it / 2].x else points[it / 2].y
            })
            inputs["labels"] = Tensor.longs(longArrayOf(n), LongArray(points.size) { if (points[it].include) 1L else 0L })
        }
        if (box != null) inputs["box"] = Tensor.floats(longArrayOf(4), floatArrayOf(box.left, box.top, box.right, box.bottom))
        val result = tensors.run(inputs, listOf("mask", "revision"))
        return PromptImage(tensors, result.getValue("revision"), result.getValue("mask"))
    }
}

class SemanticSegmentationModel internal constructor(private val tensors: TensorModel, val capability: Model.SemanticCapability) {
    /** Oriented uint8 RGB [1,H,W,3] to int64 class IDs [1,H,W] in the same coordinates. */
    fun segment(rgb: Tensor) = tensors.run(mapOf("rgb" to rgb), listOf("classes")).getValue("classes")
}

class ForegroundModel internal constructor(private val tensors: TensorModel) {
    fun segmentAligned(rgb: Tensor): AlignedMask {
        val result = tensors.run(mapOf("rgb" to rgb), listOf("canvas", "mask"))
        return AlignedMask(result.getValue("canvas"), result.getValue("mask"))
    }

    fun segment(rgb: Tensor) = tensors.run(mapOf("rgb" to rgb), listOf("mask")).getValue("mask")
}

/** One complete mono float32 prediction at its source sample rate. */
class Waveform internal constructor(val samples: Tensor, val sampleRate: Int)

class CTCModel internal constructor(private val tensors: TensorModel) {
    /** One unpadded clip of normalized mono Float32 PCM shaped [1, samples]. */
    fun transcribe(pcm: Tensor, sampleRate: Int): String {
        val rate = Tensor.longs(longArrayOf(1), longArrayOf(sampleRate.toLong()))
        val text = tensors.run(mapOf("pcm" to pcm, "sample_rate" to rate), listOf("text")).getValue("text")
        check(text.dtype == 2 && text.shape.singleOrNull() == text.data.size.toLong()) {
            "Expected a UTF-8 CTC text vector. Check the native SDK version."
        }
        return text.data.decodeToString(throwOnInvalidSequence = true)
    }
}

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

/** Original envelope inside a committed journal. Zero denotes an inapplicable counter. */
class Publication internal constructor(header: LongArray, row: Array<Any?>) {
    enum class Kind { MATERIALIZED, EVENT, REVISION, COMMIT }
    enum class Operation { NONE, APPEND, REPLACE, RETRACT, FINALIZE }

    val kind = Kind.entries[header[0].toInt() - 1]
    val operation = Operation.entries[header[1].toInt()]
    val provisional = header[2] != 0L
    val sequence = header[3].toULong()
    val revision = header[4].toULong()
    val lineage = header[5].toULong()
    val base = header[6].toULong()
    val transaction = header[7].toULong()
    val baseline = header[8].toULong()
    val output = (row[0] as ByteArray).decodeToString(throwOnInvalidSequence = true)
    val stream = (row[1] as ByteArray).decodeToString(throwOnInvalidSequence = true)
    val payload = row[2] as Tensor?
}

/** Finite, committed records. Copy on the model worker before crossing coroutine boundaries. */
class PublicationModel internal constructor(private val live: () -> Long) {
    fun run(inputs: Map<String, Tensor>, maxItems: Int, maxBytes: Int): List<Publication> {
        require(maxItems > 0 && maxBytes > 0) { "Use positive publication item and byte limits." }
        val pairs = inputs.toList()
        val journal = ModelNative.publish(live(), Array(pairs.size) { pairs[it].first.utf8("Input name") },
            Array(pairs.size) { pairs[it].second }, maxItems, maxBytes)
        try {
            val header = LongArray(9)
            val records = mutableListOf<Publication>()
            while (true) {
                val row = ModelNative.next(journal, header) ?: return records
                records.add(Publication(header, row))
            }
        } finally {
            ModelNative.releaseJournal(journal)
        }
    }
}

data class BaselineCursor(val output: String, val stream: String, val head: ULong,
                          val sequence: ULong, val lineage: ULong, val closed: Boolean)

data class PreviewDecision(val transaction: ULong, val baseline: ULong, val outcome: Outcome) {
    enum class Reason { EXECUTION, CANCELLATION, COMMIT }
    sealed interface Outcome
    object Committed : Outcome
    data class Aborted(val reason: Reason, val cursors: List<BaselineCursor>, val diagnostic: String?) : Outcome
}

/** Call on the owning worker. Return false to cancel and always reconcile the decision. */
class PreviewModel internal constructor(private val live: () -> Long) {
    fun preview(inputs: Map<String, Tensor>, maxItems: Int, maxBytes: Int, queueBytes: Int,
                queueItems: Int = 1, receive: (Publication) -> Boolean): PreviewDecision {
        val pairs = inputs.toList()
        val run = StreamNative.startPreview(live(), Array(pairs.size) { pairs[it].first.utf8("Input name") },
            Array(pairs.size) { pairs[it].second }, maxItems, maxBytes, queueItems, queueBytes)
        try {
            val header = LongArray(9)
            while (true) {
                val row = StreamNative.previewNext(run, header) ?: break
                if (!receive(Publication(header, row))) {
                    StreamNative.cancel(run)
                    break
                }
            }
            val diagnostic = StreamNative.decision(run, header)?.decodeToString()
            val result = if (header[0] == 1L) PreviewDecision.Committed else {
                val fields = LongArray(4)
                val cursors = List(header[4].toInt()) { index ->
                    val names = StreamNative.cursor(run, index, fields)
                    BaselineCursor(names[0].decodeToString(), names[1].decodeToString(),
                        fields[0].toULong(), fields[1].toULong(), fields[2].toULong(), fields[3] != 0L)
                }
                PreviewDecision.Aborted(PreviewDecision.Reason.entries[header[1].toInt() - 1], cursors, diagnostic)
            }
            return PreviewDecision(header[2].toULong(), header[3].toULong(), result)
        } finally {
            StreamNative.close(run, false)
        }
    }
}

data class Entailment(val entailmentLogit: Float, val entailment: Float, val neutral: Float, val contradiction: Float)

class EntailmentModel internal constructor(private val tensors: TensorModel) {
    /** Relative weights across alternatives. Indices refer to the original hypotheses. */
    suspend fun rank(premise: String, hypotheses: List<String>): Classification {
        require(hypotheses.isNotEmpty()) { "Provide at least one hypothesis to rank." }
        val context = currentCoroutineContext()
        val logits = FloatArray(hypotheses.size)
        for ((i, hypothesis) in hypotheses.withIndex()) {
            context.ensureActive()
            logits[i] = compare(premise, hypothesis).entailmentLogit
        }
        context.ensureActive()
        val input = Tensor.floats(longArrayOf(logits.size.toLong()), logits)
        return decodeRanking(tensors.run(mapOf("entailment_logits" to input), listOf("indices", "probabilities")))
    }

    fun compare(premise: String, hypothesis: String): Entailment {
        fun text(value: String): Tensor {
            val bytes = value.encodeToByteArray(throwOnInvalidSequence = true)
            return Tensor(2, longArrayOf(bytes.size.toLong()), bytes)
        }
        val result = tensors.run(mapOf("premise" to text(premise), "hypothesis" to text(hypothesis)),
            listOf("probabilities", "entailment_logit"))
        val scores = result.getValue("probabilities").toFloatArray()
        val logit = result.getValue("entailment_logit").toFloatArray().single()
        check(scores.size == 3) { "Expected three entailment probabilities. Check the native SDK version." }
        return Entailment(logit, scores[0], scores[1], scores[2])
    }
}
