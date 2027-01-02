package ai.nxrt.playground

import ai.nxrt.Classification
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

    fun classify(pixels: FloatArray, host: ai.nxrt.ConcurrencyLimiter? = null): Classification {
        checkLocal()
        return Stage.withModel("mnist", file, admission = host) { model ->
            val image = Tensor.floats(longArrayOf(1, 1, 28, 28), pixels)
            val ranking = model.prepareClassifier().classify(image)
            check(ranking.indices.size == 10) { "Expected ten digit classes. Check the installed model." }
            ranking
        }
    }
}
