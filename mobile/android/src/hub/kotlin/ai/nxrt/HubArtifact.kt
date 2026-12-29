package ai.nxrt

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.OutputStream
import java.net.URL
import javax.net.ssl.HttpsURLConnection
import org.json.JSONObject

/** Payload storage only. Null shortfall means the host did not supply a disk budget. */
data class InstallReport(
    val downloadBytes: Long, val installedBytes: Long, val peakPayloadBytes: Long,
    val availableBytes: Long?, val shortfallBytes: Long?, val explanation: String
)

/** One explicit, pinned file. Run network and disk operations on a worker thread.
 * A verified file may still require other assets or unsupported operators.
 */
class HubArtifact(val descriptor: String, private val maxBytes: Long) {
    private val json = descriptor.encoded()
    init {
        require(maxBytes > 0 && json.size <= 32768) { "Provide a positive byte limit and at most 32 KiB of JSON" }
    }
    val url = URL(HubNative.url(json, maxBytes).decodeToString())
    val bytes = JSONObject(descriptor).getLong("bytes")
    private val basename = HubNative.basename(json, maxBytes).decodeToString()

    companion object {
        /** Resolve metadata only. Obtain user consent before downloading the selected file. */
        fun resolve(repository: String, filename: String, maxBytes: Long, revision: String = "main",
                    maxFiles: Int = 10000, checkCancelled: () -> Unit = {}): HubArtifact {
            require(maxBytes > 0 && maxFiles > 0) { "Provide positive byte and file limits" }
            val repo = repository.encoded()
            val rev = revision.encoded()
            val name = filename.encoded()
            val address = URL(HubNative.metadata(repo, rev).decodeToString())
            val listing = ByteArrayOutputStream()
            read(address, 8L * 1024 * 1024, listing, checkCancelled)
            val data = HubNative.resolve(repo, rev, name, listing.toByteArray(), maxBytes, maxFiles)
            return HubArtifact(data.decodeToString(), maxBytes)
        }
    }

    /** No I/O. Assumes a fresh download and verified copy on the same volume. */
    fun inspectInstall(availableBytes: Long? = null): InstallReport {
        require(availableBytes == null || availableBytes >= 0) { "Provide a nonnegative disk budget or null" }
        require(bytes <= Long.MAX_VALUE / 2) { "Installation exceeds the storage counter. Choose a smaller file." }
        val report = JSONObject(HubNative.inspect(json, maxBytes, availableBytes ?: -1L).decodeToString())
        return InstallReport(report.getLong("downloadBytes"), report.getLong("installedBytes"),
            report.getLong("peakPayloadBytes"), availableBytes,
            if (report.isNull("shortfallBytes")) null else report.getLong("shortfallBytes"),
            report.getString("explanation"))
    }

    /** For existence checks or deletion. Call open before use. */
    fun file(directory: File) = File(directory, basename)

    /** Revalidate an installed artifact without network access. */
    fun open(directory: File) = File(HubNative.open(json, maxBytes, directory.absolutePath.encoded()).decodeToString())

    /** Import a caller-owned transfer. Retains the original file. */
    fun install(transfer: File, directory: File): File {
        val path = HubNative.install(json, maxBytes, directory.absolutePath.encoded(), transfer.absolutePath.encoded())
        return File(path.decodeToString())
    }

    /** Stream to disk. Allow space for the transfer and a verified copy. */
    fun download(directory: File, checkCancelled: () -> Unit = {}): File {
        check(directory.isDirectory || directory.mkdirs() || directory.isDirectory) { "Cannot create model store $directory" }
        val stage = File.createTempFile("hub", ".part", directory)
        try {
            stage.outputStream().use { read(url, bytes, it, checkCancelled) }
            checkCancelled()
            return install(stage, directory)
        } finally {
            stage.delete()
        }
    }
}

private fun String.encoded(): ByteArray {
    require('\u0000' !in this) { "Hub strings cannot contain NUL bytes" }
    return encodeToByteArray(throwOnInvalidSequence = true)
}

private fun read(url: URL, limit: Long, out: OutputStream, checkCancelled: () -> Unit) {
    checkCancelled()
    val request = url.openConnection() as HttpsURLConnection
    request.connectTimeout = 15000
    request.readTimeout = 20000
    request.useCaches = false
    try {
        val status = request.responseCode
        check(status == 200 && request.url.protocol == "https") {
            "Hugging Face returned HTTP $status. Check public access and revision."
        }
        check(request.contentLengthLong <= limit) { "Response exceeds $limit bytes. Check the selected revision." }
        val buffer = ByteArray(65536)
        var left = limit
        request.inputStream.use { stream ->
            while (true) {
                checkCancelled()
                val count = stream.read(buffer)
                if (count < 0) break
                check(count <= left) { "Response exceeded $limit bytes. Retry the pinned revision." }
                out.write(buffer, 0, count)
                left -= count
            }
        }
    } finally {
        request.disconnect()
    }
}

private object HubNative {
    init { System.loadLibrary("nxrt_jni") }

    external fun metadata(repo: ByteArray, revision: ByteArray): ByteArray
    external fun resolve(repo: ByteArray, revision: ByteArray, filename: ByteArray,
                         listing: ByteArray, limit: Long, count: Int): ByteArray
    external fun inspect(json: ByteArray, limit: Long, available: Long): ByteArray
    external fun url(json: ByteArray, limit: Long): ByteArray
    external fun basename(json: ByteArray, limit: Long): ByteArray
    external fun open(json: ByteArray, limit: Long, root: ByteArray): ByteArray
    external fun install(json: ByteArray, limit: Long, root: ByteArray, transfer: ByteArray): ByteArray
}
