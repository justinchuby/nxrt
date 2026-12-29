package ai.nxrt.playground

import java.io.File
import java.nio.file.Files
import java.nio.file.LinkOption.NOFOLLOW_LINKS
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** Process-wide ownership for unique app-private installation paths. A sibling
 * marker survives cancellation or death during recursive removal. */
internal object ModelFiles {
    private const val retired = ".delete-"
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
