package ai.nxrt

import android.os.StatFs
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** One private staging directory per pinned URL. Only the final rename publishes a model. */
class HubInstaller(private val directory: File, private val source: (HubArtifact) -> ModelSource = { it }) {
    private class Install(val identities: List<HubArtifact.Identity>, val worker: Deferred<File>, val bytes: MutableStateFlow<Long>) {
        var subscribers = 0
    }

    companion object {
        const val limit = 64L * 1024 * 1024
        const val ceiling = 4096L * 1024 * 1024
        const val graphCeiling = 2048L * 1024 * 1024

        fun checkBudget(files: List<HubArtifact>, budget: Long) {
            var remaining = minOf(budget, ceiling)
            for (file in files) {
                require(file.bytes <= remaining) {
                    "Download exceeds the model limit. Raise it or choose a smaller model."
                }
                remaining -= file.bytes
            }
            val graph = files.first()
            require(!graph.url.path.endsWith(".onnx", true) || graph.bytes <= graphCeiling) {
                "Binary ONNX graphs must fit in 2 GiB. Use external weights or a package."
            }
        }

        private const val record = "download.json"
        private val names = Regex("HubDownload-[a-f0-9]{64}")
        private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        private val jobs = mutableMapOf<File, Install>()
    }

    data class Item(val root: File, val selection: HubSelection?) {
        val files get() = selection?.files.orEmpty()
    }

    private fun stage(pin: HubArtifact): File {
        val hash = MessageDigest.getInstance("SHA-256").digest(pin.url.toString().encodeToByteArray())
        return File(directory, "HubDownload-" + hash.joinToString("") { "%02x".format(it) })
    }

    private fun read(root: File): HubSelection {
        val selection = HubSelection.read(File(root, record), ceiling)
        check(stage(selection.files.first()) == root) { "Download journal does not match its directory." }
        return selection
    }

    /** List incomplete transfers on an I/O worker. Invalid journals may only be discarded. */
    fun list() = checkNotNull(if (directory.exists()) directory.listFiles() else emptyArray<File>()) { "Cannot list unfinished downloads." }
        .filter { names.matches(it.name) && it.isDirectory && !Files.isSymbolicLink(it.toPath()) }
        .sortedBy { it.name }
        .map { Item(it, runCatching { read(it) }.getOrNull()) }

    fun discard(item: Item) = synchronized(jobs) {
        check(item.root.canonicalFile !in jobs) { "This download is active." }
        // The stage is keyed by entrypoint. A later plan can use different companions.
        val current = list().singleOrNull { it.root == item.root }
        check(current != null && current.selection?.identities == item.selection?.identities) {
            "This download changed or was removed. Refresh the list and try again."
        }
        ModelStore.deleteTree(current.root.toPath())
    }

    /** Return the committed store root. The last caller cancelling pauses the transfer. */
    suspend fun install(pin: HubArtifact, companions: List<HubArtifact> = emptyList(), budget: Long = limit,
                        progress: (Long, Long) -> Unit = { _, _ -> }): File {
        return install(HubSelection(pin, companions, budget), budget, progress)
    }

    /** Recheck the current budget when resuming a saved plan. */
    suspend fun install(selection: HubSelection, budget: Long = limit, progress: (Long, Long) -> Unit = { _, _ -> }): File {
        val files = selection.files
        checkBudget(files, budget)
        val root = stage(files.first())
        Files.createDirectories(directory.toPath())
        val key = root.canonicalFile
        val caller = currentCoroutineContext()
        val job = synchronized(jobs) {
            val existing = jobs[key]
            val install = if (existing != null) {
                check(existing.identities == selection.identities && existing.subscribers > 0) {
                    "Another download plan is active or stopping. Wait for it to finish or resume the saved plan."
                }
                existing
            } else {
                prepare(selection, root)
                caller.ensureActive()
                val bytes = MutableStateFlow(0L)
                val worker = scope.async(start = CoroutineStart.LAZY) {
                    val dest = ModelStore.destination(directory)
                    ModelStore.reserving(dest, selection.bytes) {
                        transfer(selection, root, dest, bytes)
                    }
                }
                Install(selection.identities, worker, bytes).also { created ->
                    jobs[key] = created
                    worker.invokeOnCompletion { synchronized(jobs) { jobs.remove(key, created) } }
                }
            }
            install.subscribers++
            install
        }
        try {
            return coroutineScope {
                val relay = launch(start = CoroutineStart.UNDISPATCHED) {
                    job.bytes.collect { progress(it, selection.bytes) }
                }
                try {
                    val result = job.worker.await()
                    relay.cancel()
                    relay.join()
                    progress(selection.bytes, selection.bytes)
                    result
                } finally {
                    relay.cancel()
                }
            }
        } finally {
            synchronized(jobs) {
                if (--job.subscribers == 0) job.worker.cancel()
            }
        }
    }

    private fun prepare(selection: HubSelection, root: File) {
        if (root.exists()) {
            check(!Files.isSymbolicLink(root.toPath()) &&
                runCatching { read(root).identities == selection.identities }.getOrDefault(false)) {
                "Different or unreadable download plan. Resume or discard the saved download first."
            }
        } else {
            Files.createDirectory(root.toPath())
            val temp = File(root, "plan.tmp")
            temp.writeText(selection.descriptor)
            Files.move(temp.toPath(), File(root, record).toPath(), ATOMIC_MOVE)
        }
    }

    private suspend fun transfer(selection: HubSelection, root: File, dest: File, bytes: MutableStateFlow<Long>): File {
        val files = selection.files
        val task = currentCoroutineContext()
        val payloads = files.map { it.file(root).name }.toSet()
        var completed = 0L
        for (artifact in files) {
            task.ensureActive()
            if (runCatching { artifact.open(root) }.isFailure) {
                val free = runCatching { StatFs(root.path).availableBytes }.getOrNull()
                val staged = source(artifact).stage(root, StagingPolicy(artifact.bytes, free), progress = { received, _ ->
                    bytes.value = completed + received.coerceIn(0, artifact.bytes)
                }) { task.ensureActive() }
                check(staged.absoluteFile.parentFile?.canonicalFile == root.canonicalFile &&
                    Files.isRegularFile(staged.toPath(), java.nio.file.LinkOption.NOFOLLOW_LINKS)) {
                    "The source must return a regular file inside the staging directory."
                }
                if (staged.name != artifact.file(root).name) {
                    check(staged.name !in payloads && staged.name != record && staged.name != "hub.json") {
                        "The source returned a reserved path. Stage a distinct file for each pin."
                    }
                    try {
                        task.ensureActive()
                        artifact.install(staged, root)
                    } finally {
                        Files.deleteIfExists(staged.toPath())
                    }
                }
            }
            completed += artifact.bytes
            bytes.value = completed
        }
        task.ensureActive()
        // A later source can change an earlier payload in the shared stage.
        // Validate the complete snapshot before publishing any of it.
        selection.open(root)
        task.ensureActive()
        // A verified file can bypass a stale partial from a previous attempt.
        // Keep the journal through cancellation, never in the published model.
        val journal = File(root, ".transfers").toPath()
        if (Files.exists(journal, java.nio.file.LinkOption.NOFOLLOW_LINKS)) {
            ModelStore.deleteTree(journal)
        }
        check(checkNotNull(root.list()).all { it in payloads || it == record || it == "hub.json" }) {
            "Unexpected staging files. Discard the download and retry."
        }
        val descriptor = File(root, "hub.json").toPath()
        Files.deleteIfExists(descriptor)
        Files.write(descriptor, selection.descriptor.toByteArray(), java.nio.file.StandardOpenOption.CREATE_NEW)
        task.ensureActive()
        Files.move(root.toPath(), dest.toPath(), ATOMIC_MOVE)
        File(dest, record).delete()
        return dest
    }
}
