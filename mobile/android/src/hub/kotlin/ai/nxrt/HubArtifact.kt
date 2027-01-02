package ai.nxrt

import java.io.ByteArrayOutputStream
import java.io.File
import java.net.URL
import javax.net.ssl.HttpsURLConnection
import org.json.JSONArray
import org.json.JSONObject

/** Payload storage only. Null shortfall means the host did not supply a disk budget. */
data class InstallReport(
    val downloadBytes: Long, val installedBytes: Long, val peakPayloadBytes: Long,
    val availableBytes: Long?, val shortfallBytes: Long?, val explanation: String
)

/** Offline file selection. Resolve a moving revision before asking to install. */
data class HubFileLink(val repository: String, val revision: String, val filename: String) {
    companion object {
        fun parse(link: String): HubFileLink {
            val file = JSONObject(hubNative.parseLink(link.encoded()).decodeToString())
            return HubFileLink(file.getString("repository"), file.getString("revision"), file.getString("filename"))
        }
    }
}

/** Search metadata only. A restricted entry may require authentication or license approval. */
data class HubModel(val repository: String, val revision: String, val restricted: Boolean)
data class HubFile(val name: String, val bytes: Long, val sha256: String?)

/** Publisher declarations from the current listing, separate from download identity. */
class HubNotice internal constructor(json: JSONObject) {
    val cardUrl = URL(json.getString("cardUrl"))
    val licenses = json.getJSONArray("licenses").let { ids -> List(ids.length()) { ids.getString(it) } }
    val restricted = if (json.isNull("restricted")) null else json.getBoolean("restricted")
}

/** One bounded repository snapshot. Call on a worker thread. */
class HubSnapshot private constructor(
    val repository: String, val revision: String, val files: List<HubFile>, val notice: HubNotice,
    private val listing: ByteArray, private val maxFiles: Int, private val access: HubAccess?
) {
    companion object {
        fun search(query: String, access: HubAccess? = null, checkCancelled: () -> Unit = {}): List<HubModel> {
            val address = URL(hubNative.searchUrl(query.encoded()).decodeToString())
            val data = ByteArrayOutputStream()
            read(address, 256L * 1024, checkCancelled, access = access) { bytes, count -> data.write(bytes, 0, count) }
            val models = JSONArray(hubNative.searchResults(data.toByteArray()).decodeToString())
            return List(models.length()) {
                val item = models.getJSONObject(it)
                HubModel(item.getString("repository"), item.getString("revision"), item.getBoolean("restricted"))
            }
        }

        fun browse(repository: String, revision: String = "main", maxFiles: Int = 10000,
                   access: HubAccess? = null, checkCancelled: () -> Unit = {}): HubSnapshot {
            require(maxFiles > 0)
            val repo = repository.encoded()
            val rev = revision.encoded()
            val listing = metadata(repo, rev, access, checkCancelled)
            val view = JSONObject(hubNative.browse(repo, rev, listing, maxFiles).decodeToString())
            val entries = view.getJSONArray("files")
            val files = List(entries.length()) {
                val file = entries.getJSONObject(it)
                HubFile(file.getString("name"), file.getLong("bytes"),
                    if (file.isNull("sha256")) null else file.getString("sha256"))
            }
            return HubSnapshot(repository, view.getString("revision"), files,
                HubNotice(view.getJSONObject("notice")), listing, maxFiles, access)
        }
    }

    /** Offline. Revalidate the exact path against the original listing and commit. */
    fun select(filename: String, maxBytes: Long): HubArtifact {
        require(maxBytes > 0)
        val data = hubNative.resolve(repository.encoded(), revision.encoded(), filename.encoded(), listing, maxBytes, maxFiles)
        return HubArtifact.reviewed(data, maxBytes, access)
    }
}

private fun metadata(repo: ByteArray, rev: ByteArray, access: HubAccess?, checkCancelled: () -> Unit): ByteArray {
    val address = URL(hubNative.metadata(repo, rev).decodeToString())
    val listing = ByteArrayOutputStream()
    read(address, 8L * 1024 * 1024, checkCancelled, access = access) { data, count -> listing.write(data, 0, count) }
    return listing.toByteArray()
}

/** A pinned graph and the verified payloads required by its external_data fields.
 * Persist descriptor in private app storage. All methods that touch disk or HTTP
 * must run on a worker thread. Download files only after consent.
 */
class HubGroup private constructor(
    val descriptor: String, val files: List<HubArtifact>,
    val downloadBytes: Long, val additionalPeakBytes: Long,
    private val maxBytes: Long, private val maxFiles: Int
) {

    companion object {
        /** Fetch metadata at the graph's pinned commit. No weight transfer. */
        fun plan(graph: HubArtifact, directory: File, maxBytes: Long, maxFiles: Int = 10000,
                 checkCancelled: () -> Unit = {}): HubGroup {
            require(maxBytes > 0 && maxFiles > 0)
            val pin = JSONObject(graph.descriptor)
            val listing = metadata(pin.getString("repository").encoded(), pin.getString("revision").encoded(), graph.access, checkCancelled)
            checkCancelled()
            return plan(graph, directory, listing, maxBytes, maxFiles)
        }

        /** Offline planning with an already fetched sized Hub listing. */
        fun plan(graph: HubArtifact, directory: File, listing: ByteArray, maxBytes: Long, maxFiles: Int = 10000): HubGroup {
            require(maxBytes > 0 && maxFiles > 0 && listing.size <= 8 * 1024 * 1024)
            val plan = hubNative.planExternal(graph.descriptor.encoded(), directory.absolutePath.encoded(),
                listing, maxBytes, maxFiles).decodeToString()
            val report = JSONObject(plan)
            val dependencies = report.getJSONArray("files")
            val files = List(dependencies.length()) { HubArtifact(dependencies.getJSONObject(it).toString(), maxBytes).withAccess(graph.access) }
            val peak = report.getString("additionalPeakBytes").toLongOrNull()
                ?: error("Assembly exceeds the storage counter. Choose a smaller model.")
            return HubGroup(plan, files, report.getLong("downloadBytes"), peak, maxBytes, maxFiles)
        }

        /** Reverify an app-owned plan against its installed tree without network access. */
        fun open(descriptor: String, directory: File, maxBytes: Long, maxFiles: Int = 10000): File =
            path(descriptor, directory, maxBytes, maxFiles, false)

        private fun path(plan: String, directory: File, maxBytes: Long, maxFiles: Int, publish: Boolean): File {
            val data = plan.encoded()
            require(maxBytes > 0 && maxFiles > 0 && data.size <= 8 * 1024 * 1024)
            return File(hubNative.groupPath(data, directory.absolutePath.encoded(), maxBytes, maxFiles, publish).decodeToString())
        }
    }

    /** Assemble the graph and all downloaded files under an exclusive private directory. */
    fun publish(directory: File): File = path(descriptor, directory, maxBytes, maxFiles, true)
}

/** One explicit, pinned file. Run network and disk operations on a worker thread.
 * A verified file may still require other assets or unsupported operators.
 */
class HubArtifact private constructor(val descriptor: String, private val maxBytes: Long, val notice: HubNotice?,
                                      internal val access: HubAccess? = null) : ModelSource {
    constructor(descriptor: String, maxBytes: Long) : this(descriptor, maxBytes, null)

    /** Bind network operations on this copy only. The descriptor remains credential-free. */
    fun withAccess(access: HubAccess?): HubArtifact = HubArtifact(descriptor, maxBytes, notice, access)

    private val json = descriptor.encoded()
    init {
        require(maxBytes > 0 && json.size <= 32768) { "Provide a positive byte limit and at most 32 KiB of JSON" }
    }
    val url = URL(hubNative.url(json, maxBytes).decodeToString())
    val bytes = JSONObject(descriptor).getLong("bytes")
    private val basename = hubNative.basename(json, maxBytes).decodeToString()

    override val filename: String get() = JSONObject(descriptor).getString("filename").substringAfterLast('/')

    override fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit,
                       checkCancelled: () -> Unit): File {
        require(bytes <= policy.maxBytes) { "Pinned file exceeds the model limit. Review the file size." }
        return downloadWithConnection(directory, policy.partials ?: File(directory, ".transfers"),
            progress, checkCancelled, policy.availableBytes) { it.openConnection() as HttpsURLConnection }
    }

    companion object {
        internal fun reviewed(data: ByteArray, maxBytes: Long, access: HubAccess?): HubArtifact {
            val review = JSONObject(data.decodeToString())
            return HubArtifact(review.getString("descriptor"), maxBytes, HubNotice(review.getJSONObject("notice")), access)
        }

        /** Resolve metadata only. Obtain user consent before downloading the selected file. */
        fun resolve(repository: String, filename: String, maxBytes: Long, revision: String = "main",
                    maxFiles: Int = 10000, access: HubAccess? = null, checkCancelled: () -> Unit = {}): HubArtifact {
            require(maxBytes > 0 && maxFiles > 0) { "Provide positive byte and file limits" }
            val repo = repository.encoded()
            val rev = revision.encoded()
            val name = filename.encoded()
            val data = hubNative.resolve(repo, rev, name, metadata(repo, rev, access, checkCancelled), maxBytes, maxFiles)
            return HubArtifact.reviewed(data, maxBytes, access)
        }
    }

    /** Unverified suffix for inspection only. Never publishes or resumes a transfer. */
    fun previewTail(maxBytes: Int = 262144, checkCancelled: () -> Unit = {}): ByteArray =
        previewWithConnection(maxBytes, checkCancelled) { it.openConnection() as HttpsURLConnection }

    internal fun previewWithConnection(maxBytes: Int, checkCancelled: () -> Unit,
                                       connect: (URL) -> HttpsURLConnection): ByteArray {
        require(maxBytes in 1..262144 && bytes > 0) { "Choose 1 to 262144 preview bytes." }
        val size = minOf(bytes, maxBytes.toLong()).toInt()
        val start = bytes - size
        val data = java.io.ByteArrayOutputStream(size)
        read(url, bytes, checkCancelled, start, connect, access = access, preview = true, accept = { status, range ->
            check(status == 206 && range == "bytes $start-${bytes - 1}/$bytes") {
                "Expected the exact preview range. No full download requested."
            }
        }) { buffer, count -> data.write(buffer, 0, count) }
        checkCancelled()
        check(data.size() == size) { "Incomplete preview. Retry the pinned revision." }
        return data.toByteArray()
    }

    /** No I/O. Assumes a fresh download and verified copy on the same volume. */
    fun inspectInstall(availableBytes: Long? = null): InstallReport {
        require(availableBytes == null || availableBytes >= 0) { "Provide a nonnegative disk budget or null" }
        require(bytes <= Long.MAX_VALUE / 2) { "Installation exceeds the storage counter. Choose a smaller file." }
        val report = JSONObject(hubNative.inspect(json, maxBytes, availableBytes ?: -1L).decodeToString())
        return InstallReport(report.getLong("downloadBytes"), report.getLong("installedBytes"),
            report.getLong("peakPayloadBytes"), availableBytes,
            if (report.isNull("shortfallBytes")) null else report.getLong("shortfallBytes"),
            report.getString("explanation"))
    }

    /** Credential-free identity. Use URL text so equality never performs DNS lookups. */
    data class Identity internal constructor(val url: String, val bytes: Long, private val basename: String)

    // Rust derives the content-addressed basename from the pin's digest.
    val identity = Identity(url.toExternalForm(), bytes, basename)

    /** For existence checks or deletion. Call open before use. */
    fun file(directory: File) = File(directory, basename)

    /** Revalidate an installed artifact without network access. */
    fun open(directory: File) = File(hubNative.open(json, maxBytes, directory.absolutePath.encoded()).decodeToString())

    /** Import a caller-owned transfer. Retains the original file. */
    fun install(transfer: File, directory: File): File {
        val path = hubNative.install(json, maxBytes, directory.absolutePath.encoded(), transfer.absolutePath.encoded())
        return File(path.decodeToString())
    }

    /** Throw from checkCancelled to pause. Reuse the private cache to resume.
     * Progress runs on this worker and can reset when a server ignores Range.
     * Only a successful return denotes a verified installation.
     */
    fun download(directory: File, cache: File = File(directory, ".transfers"),
                 progress: (Long, Long) -> Unit = { _, _ -> }, checkCancelled: () -> Unit = {}): File =
        downloadWithConnection(directory, cache, progress, checkCancelled) { it.openConnection() as HttpsURLConnection }

    /** Check free space for the remaining payload with the default cache on the installation volume.
     * Supply a fresh estimate or null to skip this check. */
    fun download(directory: File, availableBytes: Long?,
                 progress: (Long, Long) -> Unit = { _, _ -> }, checkCancelled: () -> Unit = {}): File =
        downloadWithConnection(directory, progress = progress, checkCancelled = checkCancelled,
            availableBytes = availableBytes) { it.openConnection() as HttpsURLConnection }

    internal fun downloadWithConnection(directory: File, cache: File = File(directory, ".transfers"),
                                        progress: (Long, Long) -> Unit = { _, _ -> },
                                        checkCancelled: () -> Unit = {},
                                        availableBytes: Long? = null,
                                        connect: (URL) -> HttpsURLConnection): File {
        require(availableBytes == null || availableBytes >= 0) { "Provide a nonnegative disk budget or null" }
        checkCancelled()
        access?.checkActive()
        val position = LongArray(1)
        val handle = hubNative.begin(json, maxBytes, cache.absolutePath.encoded(), position)
        try {
            var offset = position[0]
            if (availableBytes != null) {
                val needed = inspectInstall().peakPayloadBytes - offset
                check(availableBytes >= needed) {
                    "Insufficient disk space. Free another ${needed - availableBytes} B and retry."
                }
            }
            progress(offset, bytes)
            if (offset < bytes) {
                read(url, bytes, checkCancelled, offset, connect, access = access, accept = { status, range ->
                    hubNative.accept(handle, status, range?.encoded())
                    if (status == 200 && offset != 0L) {
                        offset = 0
                        progress(0, bytes)
                    }
                }) { buffer, count ->
                    hubNative.write(handle, buffer, count)
                    offset += count
                    progress(offset, bytes)
                }
            }
            checkCancelled()
            access?.checkActive()
            return File(hubNative.finish(handle, directory.absolutePath.encoded()).decodeToString())
        } finally {
            hubNative.release(handle)
        }
    }
}

private fun String.encoded(): ByteArray {
    require('\u0000' !in this) { "Hub strings cannot contain NUL bytes" }
    return encodeToByteArray(throwOnInvalidSequence = true)
}

private fun read(url: URL, limit: Long, checkCancelled: () -> Unit, offset: Long = 0,
                 connect: (URL) -> HttpsURLConnection = { it.openConnection() as HttpsURLConnection },
                 access: HubAccess?, preview: Boolean = false, accept: ((Int, String?) -> Unit)? = null, consume: (ByteArray, Int) -> Unit) {
    var target = url
    var onHub = true
    for (hop in 0..8) {
        checkCancelled()
        check(target.protocol == "https" && target.host.isNotEmpty() && target.userInfo == null) {
            "Expected an HTTPS Hub destination without embedded credentials. Check the link."
        }
        // Never re-enable authentication after leaving the canonical Hub origin.
        onHub = onHub && target.toExternalForm().startsWith("https://huggingface.co/")
        access?.checkActive()
        val request = connect(target)
        try {
            // Rebuild the GET at each hop so the CDN receives the original range.
            request.instanceFollowRedirects = false
            request.connectTimeout = 15000
            request.readTimeout = 20000
            request.useCaches = false
            request.setRequestProperty("Accept-Encoding", "identity")
            if (preview) request.setRequestProperty("Range", "bytes=$offset-${limit - 1}")
            else if (offset > 0) request.setRequestProperty("Range", "bytes=$offset-")
            access?.register(request, onHub)
            val status = request.responseCode
            access?.checkActive()
            when (status) {
                301, 302, 303, 307, 308 -> {
                    val location = request.getHeaderField("Location")
                    if (hop == 8 || location.isNullOrBlank()) break
                    target = try {
                        URL(target, location)
                    } catch (_: java.net.MalformedURLException) {
                        break
                    }
                    continue
                }
                401, 403 -> error("Hugging Face returned HTTP $status. Check access or choose a public model.")
                429 -> error("Hugging Face rate limit (HTTP 429). Wait before retrying the download.")
                200, 206 -> Unit
                else -> error("Hugging Face returned HTTP $status. Check public access and revision.")
            }
            readBody(request, status, limit, offset, {
                checkCancelled()
                access?.checkActive()
            }, accept, consume)
            access?.checkActive()
            return
        } finally {
            access?.remove(request)
            request.disconnect()
        }
    }
    error("Invalid or excessive Hub redirects. Check the link and retry.")
}

private fun readBody(request: HttpsURLConnection, status: Int, limit: Long, offset: Long,
                     checkCancelled: () -> Unit, accept: ((Int, String?) -> Unit)?,
                     consume: (ByteArray, Int) -> Unit) {
    var left = if (status == 206) limit - offset else limit
    check(request.contentLengthLong <= left) { "Response exceeds $left bytes. Check the selected revision." }
    if (accept != null) {
        check((request.contentEncoding ?: "identity").equals("identity", ignoreCase = true)) {
            "Retry with an uncompressed Hub response."
        }
        accept(status, request.getHeaderField("Content-Range"))
    } else check(status == 200) {
        "Hugging Face returned HTTP $status. Check public access and revision."
    }
    val buffer = ByteArray(65536)
    request.inputStream.use { stream ->
        while (true) {
            checkCancelled()
            val count = stream.read(buffer, 0, minOf(left, buffer.size.toLong() - 1).toInt() + 1)
            checkCancelled()
            if (count < 0) break
            check(count <= left) { "Response exceeded $limit bytes. Retry the pinned revision." }
            consume(buffer, count)
            left -= count
        }
    }
}

private val hubNative get() = nativeBinding(HubNative)

private object HubNative {

    external fun planExternal(graph: ByteArray, root: ByteArray, listing: ByteArray, limit: Long, count: Int): ByteArray
    external fun groupPath(plan: ByteArray, root: ByteArray, limit: Long, count: Int, publish: Boolean): ByteArray
    external fun begin(json: ByteArray, limit: Long, cache: ByteArray, offset: LongArray): Long
    external fun accept(handle: Long, status: Int, range: ByteArray?)
    external fun write(handle: Long, data: ByteArray, count: Int)
    external fun finish(handle: Long, root: ByteArray): ByteArray
    external fun release(handle: Long)
    external fun parseLink(link: ByteArray): ByteArray
    external fun searchUrl(query: ByteArray): ByteArray
    external fun searchResults(data: ByteArray): ByteArray
    external fun browse(repo: ByteArray, rev: ByteArray, listing: ByteArray, count: Int): ByteArray
    external fun metadata(repo: ByteArray, revision: ByteArray): ByteArray
    external fun resolve(repo: ByteArray, revision: ByteArray, filename: ByteArray,
                         listing: ByteArray, limit: Long, count: Int): ByteArray
    external fun inspect(json: ByteArray, limit: Long, available: Long): ByteArray
    external fun url(json: ByteArray, limit: Long): ByteArray
    external fun basename(json: ByteArray, limit: Long): ByteArray
    external fun open(json: ByteArray, limit: Long, root: ByteArray): ByteArray
    external fun install(json: ByteArray, limit: Long, root: ByteArray, transfer: ByteArray): ByteArray
}
