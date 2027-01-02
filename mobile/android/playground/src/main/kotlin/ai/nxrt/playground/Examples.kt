package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.HubInstaller
import ai.nxrt.HubSelection
import android.content.Context
import kotlinx.coroutines.CancellationException

internal val modelLimitsMiB = listOf(64, 256, 1024, 4096)

internal class Demo(
    val scene: Scene?,
    val name: String,
    val description: String,
    val selection: HubSelection,
    val linkLabel: String? = null,
    val link: String? = null,
    val workflow: CatalogFiles? = null
) {
    val identities = selection.identities
    val files = selection.files
    val bytes = selection.bytes
    val requiredMiB = modelLimitsMiB.first { bytes <= it * 1048576L }
}

internal class Examples(val demos: List<Demo>, val unavailable: List<String>) {
    operator fun get(scene: Scene) = demos.singleOrNull { it.scene == scene }
}

internal fun Context.examples(scene: Scene?) = readExamples(scene) { name ->
    assets.open(name).bufferedReader().use { it.readText() }
}

/** Read only the requested example on an I/O worker. Never admit a partial selection. */
internal fun readExamples(scene: Scene?, read: (String) -> String): Examples {
    val demos = mutableListOf<Demo>()
    val unavailable = mutableListOf<String>()
    fun selection(name: String, cap: Long, companion: String? = null): HubSelection {
        val model = HubArtifact(read("$name.json"), cap)
        val extra = companion?.let { HubArtifact(read("$it.json"), cap) }
        return HubSelection(model, listOfNotNull(extra), HubInstaller.ceiling)
    }
    fun example(task: Scene?, name: String, description: String, linkLabel: String? = null,
                link: String? = null, folder: String? = null, pins: () -> HubSelection) {
        if (scene != null && scene != task) return
        try {
            val selection = pins()
            demos += Demo(task, name, description, selection, linkLabel, link,
                folder?.let { CatalogFiles(it, selection) })
        } catch (error: CancellationException) {
            throw error
        } catch (_: Exception) {
            unavailable += name
        }
    }
    example(Scene.Captions, "Nano", "Cohere Transcribe 2 Nano · Q4 · 14 languages · Apache 2.0",
        "Review Nano model", "https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX") {
        HubSelection.restore(read("cohere.json"), HubInstaller.ceiling).also { CatalogFiles("nanoFeatures", it) }
    }
    example(Scene.Art, "Kolam Kala", "ai-journey-india/kolam-kala-dcgan · MIT") {
        selection("kolam", 3_000_000)
    }
    example(Scene.Voice, "MMS voice", "Xenova/mms-tts-eng · Base model CC BY-NC 4.0 · Noncommercial use only",
        "Review MMS voice license", "https://huggingface.co/facebook/mms-tts-eng", folder = "mms") {
        selection("mms", 120_000_000, "mms_vocab")
    }
    example(Scene.Segment, "U²-Net", "nfa04/u2netp-onnx · Apache-2.0") {
        selection("u2netp", 5_000_000)
    }
    example(Scene.Photo, "MobileNetV2", "onnxmodelzoo/mobilenetv2-12 · Apache-2.0") {
        selection("mobilenet", 16_000_000)
    }
    example(Scene.Story, "TinyStories", "onnx-community/TinyStories-1M-ONNX · License unspecified",
        "Review model card", "https://huggingface.co/onnx-community/TinyStories-1M-ONNX", folder = "tiny") {
        selection("tiny", 16_000_000, "tiny_tokenizer")
    }
    example(Scene.Decision, "MobileBERT", "Xenova/mobilebert-uncased-mnli · License unspecified",
        "Review MobileBERT model card", "https://huggingface.co/Xenova/mobilebert-uncased-mnli", folder = "mnli") {
        selection("mnli", 32_000_000, "mnli_tokenizer")
    }
    example(Scene.Transcribe, "NeMo", "branchkit/nemo-ctc-en-conformer-small-onnx · CC BY 4.0") {
        selection("nemo", 30_000_000)
    }
    example(null, "Starling", "PengChengStarling · 8 languages · License unspecified",
        "Review Starling model and samples",
        "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10") {
        HubSelection.restore(read("starling.json"), HubInstaller.ceiling).also { CatalogFiles("starlingEncoder", it) }
    }
    return Examples(demos, unavailable)
}
