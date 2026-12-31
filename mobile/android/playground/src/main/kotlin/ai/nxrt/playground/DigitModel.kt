package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Tensor
import java.io.File
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONObject

/** Only constructed from the descriptor bundled with the app. */
internal class DigitModel(entry: JSONObject, private val directory: File) {
    val repository = entry.getString("repository")
    val revision = entry.getString("revision")
    val license = entry.getString("license")
    val bytes = entry.getInt("bytes")
    val artifact = HubArtifact(entry.toString(), 1024 * 1024)
    val filename = entry.getString("filename")
    val file = artifact.file(directory)

    fun checkLocal() {
        artifact.open(directory)
    }

    suspend fun download() {
        val context = currentCoroutineContext()
        artifact.download(directory) { context.ensureActive() }
    }

    fun classify(pixels: FloatArray, host: ai.nxrt.ConcurrencyLimiter? = null): DigitResult {
        checkLocal()
        return Stage.open("mnist", file.absolutePath, admission = host).use { session ->
            val image = Tensor.floats(longArrayOf(1, 1, 28, 28), pixels)
            val logits = session.run(mapOf("image" to image), listOf("scores")).getValue("scores")
            val scores = logits.toFloatArray()
            check(logits.shape.contentEquals(longArrayOf(1, 10)) && scores.size == 10 && scores.all { it.isFinite() }) {
                "Expected ten finite digit scores from the catalog classifier. Check the installed model."
            }
            DigitResult(scores)
        }
    }
}

/** Actual model outputs, never presented as calibrated probabilities. */
internal class DigitResult(val scores: FloatArray) {
    val winner = scores.indices.maxBy { scores[it] }
}
