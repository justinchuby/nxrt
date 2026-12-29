package ai.nxrt.playground

import ai.nxrt.Session
import ai.nxrt.Tensor
import java.io.File
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import javax.net.ssl.HttpsURLConnection
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONObject

/** Only constructed from the descriptor bundled with the app. */
internal class DigitModel(entry: JSONObject, directory: File) {
    val repository = entry.getString("repository")
    val revision = entry.getString("revision")
    val license = entry.getString("license")
    val bytes = entry.getInt("bytes")
    private val digest = entry.getString("sha256")
    private val input = entry.getString("input")
    private val output = entry.getString("output")
    private val filename = entry.getString("filename")
    val file = File(directory, "$digest.onnx")

    private fun verify(data: ByteArray) {
        val hash = MessageDigest.getInstance("SHA-256").digest(data)
            .joinToString("") { "%02x".format(it) }
        check(data.size == bytes && hash == digest) {
            "Incorrect size or SHA-256 for $filename. Download the model again."
        }
    }

    fun checkLocal() {
        check(file.length() == bytes.toLong()) { "Missing or truncated $filename. Download again." }
        verify(file.readBytes())
    }

    suspend fun download() {
        val url = URL("https://huggingface.co/$repository/resolve/$revision/$filename")
        val request = url.openConnection() as HttpsURLConnection
        request.connectTimeout = 15000
        request.readTimeout = 20000
        request.useCaches = false
        try {
            val status = request.responseCode
            check(status == 200 && request.url.protocol == "https") {
                "Hugging Face returned HTTP $status for $filename. Check your connection and retry."
            }
            val data = ByteArray(bytes)
            request.inputStream.use { stream ->
                var offset = 0
                while (offset < bytes) {
                    currentCoroutineContext().ensureActive()
                    val count = stream.read(data, offset, bytes - offset)
                    check(count > 0) { "Incomplete $filename. Retry the download." }
                    offset += count
                }
                check(stream.read() == -1) { "Unexpected extra data in $filename. Check the revision." }
            }
            verify(data)
            currentCoroutineContext().ensureActive()
            val stage = File.createTempFile("digit", ".part", file.parentFile)
            try {
                stage.writeBytes(data)
                currentCoroutineContext().ensureActive()
                Files.move(stage.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE)
            } finally {
                stage.delete()
            }
        } finally {
            request.disconnect()
        }
    }

    fun classify(pixels: FloatArray): Int {
        checkLocal()
        return Session.open(file.absolutePath).use { session ->
            val image = Tensor.floats(longArrayOf(1, 1, 28, 28), pixels)
            val logits = session.run(mapOf(input to image), listOf(output)).getValue(output)
            val scores = logits.toFloatArray()
            check(logits.shape.contentEquals(longArrayOf(1, 10)) && scores.size == 10 && scores.all { it.isFinite() }) {
                "Expected ten finite digit scores from $output. Check the installed model."
            }
            scores.indices.maxBy { scores[it] }
        }
    }
}
