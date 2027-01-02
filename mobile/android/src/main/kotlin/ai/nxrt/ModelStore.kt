package ai.nxrt

import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.util.UUID
import java.nio.file.StandardCopyOption.ATOMIC_MOVE

/** Process-wide ownership for unique app-private installation paths. A sibling
 * marker survives cancellation or death during recursive removal. */
object ModelStore {
    /** Fresh publication path in a trusted app-private directory. Never reuse installation paths. */
    fun destination(directory: File) = File(directory, "ModelLab-${UUID.randomUUID()}")

    // Resolve parent aliases without following a symlink at the installation itself.
    private fun key(root: File) = File(checkNotNull(root.absoluteFile.parentFile).canonicalFile, root.name)

    private const val retired = ".delete-"
    private val reservations = mutableMapOf<File, Long>()
    private val users = mutableMapOf<File, Int>()

    private fun valid(name: String): Boolean {
        val suffix = name.removePrefix("ModelLab-")
        return name == "ModelLab" || (suffix != name &&
            runCatching { UUID.fromString(suffix).toString() == suffix }.getOrDefault(false))
    }

    private fun marker(root: File) = File(root.parentFile, retired + root.name)
    private fun installed(root: File) = valid(root.name) && Files.isDirectory(root.toPath(), NOFOLLOW_LINKS)

    // Never follow links in damaged partial transfers or retired installations.
    internal fun deleteTree(root: Path) {
        Files.walk(root).use { paths ->
            paths.sorted(Comparator.reverseOrder()).forEach { Files.delete(it) }
        }
    }

    private fun reclaim(root: File) {
        val record = marker(root)
        if (root in users || root in reservations || !record.exists()) return
        if (Files.exists(root.toPath(), NOFOLLOW_LINKS)) {
            check(installed(root)) { "Cannot remove an invalid model directory. Check local storage." }
            deleteTree(root.toPath())
        }
        Files.delete(record.toPath())
    }

    @Synchronized fun remove(installation: File) {
        val root = key(installation)
        check(installed(root)) { "Model already removed. Reopen the library." }
        marker(root).createNewFile()
        reclaim(root)
    }

    @Synchronized fun roots(directory: File): List<File> {
        val files = checkNotNull(directory.listFiles()) { "Cannot read the model library." }
        for (file in files) {
            if (!file.name.startsWith(retired)) continue
            val name = file.name.removePrefix(retired)
            if (valid(name)) reclaim(key(File(directory, name)))
        }
        return files.filter { installed(it) && !marker(it).exists() }
    }

    data class Budget(val charged: Long, val limit: Long?)

    // The assembly can contain hard links or verified copies. Count logical
    // top-level payloads once and check filesystem headroom separately.
    private val metadata = setOf("title", "hub.json", "group.json", "pending.json", "download.json")

    fun payload(root: File): Long {
        var total = 0L
        for (file in checkNotNull(root.listFiles()) { "Cannot measure model size. Check local files." }) {
            if (file.isHidden || file.name in metadata || !Files.isRegularFile(file.toPath(), NOFOLLOW_LINKS)) continue
            total = Math.addExact(total, Files.size(file.toPath()))
        }
        return total
    }

    private fun charged(directory: File): Long {
        val parent = directory.canonicalFile
        val totals = reservations.filterKeys { it.parentFile == parent }.toMutableMap()
        for (root in checkNotNull(directory.listFiles()) { "Cannot read the model library." }) {
            if (installed(root)) totals.getOrPut(key(root)) { payload(root) }
        }
        return totals.values.fold(0L) { sum, bytes -> Math.addExact(sum, bytes) }
    }

    @Synchronized fun budget(directory: File): Budget {
        val file = File(directory, ".model-quota")
        val limit = if (file.exists()) checkNotNull(file.readText().toLongOrNull()?.takeIf { it >= 0 }) {
            "Unreadable quota. Choose a new library limit."
        } else null
        return Budget(charged(directory), limit)
    }

    @Synchronized fun setLimit(directory: File, limit: Long?) {
        val file = File(directory, ".model-quota")
        if (limit == null) {
            Files.deleteIfExists(file.toPath())
            return
        }
        check(charged(directory) <= limit) {
            "Library usage exceeds that quota. Remove models or choose a higher limit."
        }
        val temp = File.createTempFile(".quota", ".tmp", directory)
        try {
            temp.writeText(limit.toString())
            Files.move(temp.toPath(), file.toPath(), ATOMIC_MOVE)
        } finally {
            temp.delete()
        }
    }

    private fun acceptsLocalName(name: String) =
        '/' !in name && '\\' !in name && '\u0000' !in name &&
            (ModelFileFormat.fromFilename(name) != null || name.endsWith(".onnx.textproto", ignoreCase = true))

    /** Resolve one local payload under a store lease. Hub selections have their own manifest. */
    fun localFile(root: File): File {
        check(Files.isDirectory(root.toPath(), NOFOLLOW_LINKS)) {
            "Expected a private model directory. Reopen the library."
        }
        val file = root.listFiles()?.filter { it.name != "title" }?.singleOrNull()
        check(file != null && acceptsLocalName(file.name) &&
            Files.isRegularFile(file.toPath(), NOFOLLOW_LINKS) && file.length() > 0) {
            "Expected one complete local model. Reinstall the model or open its Hub selection."
        }
        return file
    }

    /** Install on an I/O worker. Supply a trusted leaf name, never a source display path. */
    suspend fun installLocal(source: ModelSource, directory: File, name: String, policy: StagingPolicy,
                             progress: (Long, Long?) -> Unit = { _, _ -> }, checkCancelled: () -> Unit = {}): File {
        require(acceptsLocalName(name)) { "Choose a local model filename without directory components." }
        checkCancelled()
        val stage = Files.createTempDirectory(directory.toPath(), "selection").toFile()
        try {
            val file = source.stage(stage, policy, progress, checkCancelled)
            val cap = minOf(policy.maxBytes, policy.availableBytes ?: Long.MAX_VALUE)
            check(stage.listFiles()?.singleOrNull() == file && Files.isRegularFile(file.toPath(), NOFOLLOW_LINKS)
                && file.length() in 1..cap) {
                "Expected one complete file in staging. Check the model source and size limit."
            }
            if (file.name != name) Files.move(file.toPath(), File(stage, name).toPath())
            File(stage, "title").writeText(source.filename.take(128))
            return publish(stage, checkCancelled)
        } finally {
            if (Files.exists(stage.toPath(), NOFOLLOW_LINKS)) deleteTree(stage.toPath())
        }
    }

    /** Publish a completed private sibling stage on the I/O worker. Failure leaves it caller-owned. */
    suspend fun publish(stage: File, checkCancelled: () -> Unit = {}): File {
        require(Files.isDirectory(stage.toPath(), NOFOLLOW_LINKS) &&
            !valid(stage.name) && !stage.name.startsWith(retired)) {
            "Choose a private staging directory outside the installed models."
        }
        val root = destination(checkNotNull(stage.absoluteFile.parentFile))
        val bytes = payload(stage)
        require(bytes > 0) { "Stage at least one nonempty top-level model file." }
        return reserving(root, bytes) {
            checkCancelled()
            Files.move(stage.toPath(), root.toPath(), ATOMIC_MOVE)
            root
        }
    }

    // Called on the install worker. Only admission and release take the monitor.
    suspend fun <T> reserving(installation: File, adding: Long, operation: suspend () -> T): T {
        val root = key(installation)
        synchronized(this) {
            check(valid(root.name) && !marker(root).exists() &&
                (!Files.exists(root.toPath(), NOFOLLOW_LINKS) || installed(root))) {
                "Invalid or retired model path. Choose a new store destination."
            }
            check(root !in reservations) { "Model installation already active. Wait and retry." }
            val usage = budget(checkNotNull(root.parentFile))
            require(adding >= 0)
            check(usage.limit == null || adding <= usage.limit - usage.charged) {
                "Library quota exceeded. Remove unused models or raise the quota and retry."
            }
            reservations[root] = Math.addExact(if (installed(root)) payload(root) else 0L, adding)
        }
        try {
            return operation()
        } finally {
            synchronized(this) {
                reservations.remove(root)
                runCatching { reclaim(root) }
            }
        }
    }

    /** Call from an I/O worker. Keep the lease until all native readers have closed. */
    suspend fun <T> withLease(installation: File, operation: suspend () -> T): T {
        val root = key(installation)
        synchronized(this) {
            check(installed(root) && !marker(root).exists()) {
                "Model removed. Reopen the library or install it again."
            }
            users[root] = users.getOrDefault(root, 0) + 1
        }
        try {
            return operation()
        } finally {
            synchronized(this) {
                val remaining = users.getValue(root) - 1
                if (remaining > 0) users[root] = remaining else {
                    users.remove(root)
                    // Preserve the result. A failed cleanup is retried on scan.
                    runCatching { reclaim(root) }
                }
            }
        }
    }
}
