package ai.nxrt.playground

import java.io.File
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.util.UUID
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** Process-wide ownership for unique app-private installation paths. A sibling
 * marker survives cancellation or death during recursive removal. */
internal object ModelFiles {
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

    private fun reclaim(root: File) {
        val record = marker(root)
        if (root in users || !record.exists()) return
        if (Files.exists(root.toPath(), NOFOLLOW_LINKS)) {
            check(installed(root)) { "Cannot remove an invalid model directory. Check local storage." }
            // Walk without following symbolic links inside a damaged installation.
            Files.walk(root.toPath()).use { paths ->
                paths.sorted(Comparator.reverseOrder()).forEach { Files.delete(it) }
            }
        }
        Files.delete(record.toPath())
    }

    @Synchronized fun remove(root: File) {
        check(installed(root)) { "Model already removed. Reopen the library." }
        marker(root).createNewFile()
        reclaim(root)
    }

    @Synchronized fun roots(directory: File): List<File> {
        val files = checkNotNull(directory.listFiles()) { "Cannot read the model library." }
        for (file in files) {
            if (!file.name.startsWith(retired)) continue
            val name = file.name.removePrefix(retired)
            if (valid(name)) reclaim(File(directory, name))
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
        val totals = reservations.filterKeys { it.parentFile == directory }.toMutableMap()
        for (root in checkNotNull(directory.listFiles()) { "Cannot read the model library." }) {
            if (installed(root)) totals.getOrPut(root) { payload(root) }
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

    // Called on the install worker. Only admission and release take the monitor.
    suspend fun <T> reserving(root: File, adding: Long, operation: suspend () -> T): T {
        synchronized(this) {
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
            synchronized(this) { reservations.remove(root) }
        }
    }

    suspend fun withLease(root: File, operation: suspend () -> Unit) {
        var acquired = false
        try {
            withContext(Dispatchers.IO) {
                synchronized(this@ModelFiles) {
                    check(installed(root) && !marker(root).exists()) {
                        "Model removed. Reopen the library or install it again."
                    }
                    users[root] = users.getOrDefault(root, 0) + 1
                    acquired = true
                }
            }
            currentCoroutineContext().ensureActive()
            operation()
        } finally {
            if (acquired) withContext(NonCancellable + Dispatchers.IO) {
                synchronized(this@ModelFiles) {
                    val remaining = users.getValue(root) - 1
                    if (remaining > 0) users[root] = remaining else {
                        users.remove(root)
                        // Preserve the operation result. A failed cleanup is retried on scan.
                        runCatching { reclaim(root) }
                    }
                }
            }
        }
    }
}
