package ai.nxrt.playground

import ai.nxrt.ModelStore
import ai.nxrt.ModelSource
import ai.nxrt.HubArtifact
import ai.nxrt.HubSelection
import ai.nxrt.StagingPolicy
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
import org.json.JSONArray

/** One private staging directory per pinned URL. Only the final rename publishes a model. */
internal class Downloads(private val directory: File, private val source: (HubArtifact) -> ModelSource = { it }) {
    private class Install(val descriptor: String, val worker: Deferred<File>, val bytes: MutableStateFlow<Long>) {
        var subscribers = 0
    }

    companion object {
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
        val file = File(root, record)
        check(!Files.isSymbolicLink(file.toPath()) && file.isFile && file.length() in 1..131072L)
        val json = JSONArray(file.readText())
        check(json.length() in 1..2)
        val files = List(json.length()) { HubArtifact(json.getString(it), ceiling) }
        checkBudget(files, ceiling)
        check(stage(files.first()) == root)
        return HubSelection(files.first(), files.drop(1), ceiling)
    }

    fun list() = checkNotNull(directory.listFiles()) { "Cannot list unfinished downloads." }
        .filter { names.matches(it.name) && it.isDirectory && !Files.isSymbolicLink(it.toPath()) }
        .sortedBy { it.name }
        .map { Item(it, runCatching { read(it) }.getOrNull()) }

    fun discard(item: Item) = synchronized(jobs) {
        check(item.root.canonicalFile !in jobs) { "This download is active." }
        check(list().any { it.root == item.root } && item.root.deleteRecursively()) {
            "Could not remove this download."
        }
    }

    suspend fun install(pin: HubArtifact, companions: List<HubArtifact>, budget: Long = limit, progress: (Long, Long) -> Unit): File {
        val files = listOf(pin) + companions
        require(files.size <= 2)
        checkBudget(files, budget)
        val selection = HubSelection(pin, companions, budget)
        val root = stage(pin)
        val key = root.canonicalFile
        val caller = currentCoroutineContext()
        val job = synchronized(jobs) {
            val existing = jobs[key]
            val install = if (existing != null) {
                check(existing.descriptor == selection.descriptor && existing.subscribers > 0) {
                    "Another download plan is active or stopping. Wait for it to finish or resume the saved plan."
                }
                existing
            } else {
                prepare(files, root)
                caller.ensureActive()
                val bytes = MutableStateFlow(0L)
                val worker = scope.async(start = CoroutineStart.LAZY) {
                    val dest = ModelStore.destination(directory)
                    ModelStore.reserving(dest, selection.bytes) {
                        transfer(selection, root, dest, bytes)
                    }
                }
                Install(selection.descriptor, worker, bytes).also { created ->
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

    private fun prepare(files: List<HubArtifact>, root: File) {
        val descriptors = files.map { it.descriptor }
        if (root.exists()) {
            check(!Files.isSymbolicLink(root.toPath()) &&
                runCatching { read(root).files.map { it.descriptor } }.getOrNull() == descriptors) {
                "Different or unreadable download plan. Resume or discard the saved download first."
            }
        } else {
            Files.createDirectory(root.toPath())
            val temp = File(root, "plan.tmp")
            temp.writeText(JSONArray(descriptors).toString())
            Files.move(temp.toPath(), File(root, record).toPath(), ATOMIC_MOVE)
        }
    }

    private suspend fun transfer(selection: HubSelection, root: File, dest: File, bytes: MutableStateFlow<Long>): File {
        val files = selection.files
        val task = currentCoroutineContext()
        var completed = 0L
        for (artifact in files) {
            task.ensureActive()
            if (runCatching { artifact.open(root) }.isFailure) {
                val free = runCatching { StatFs(root.path).availableBytes }.getOrNull()
                source(artifact).stage(root, StagingPolicy(artifact.bytes, free), progress = { received, _ ->
                    bytes.value = completed + received
                }) { task.ensureActive() }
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
            Files.walk(journal).use { paths ->
                paths.sorted(Comparator.reverseOrder()).forEach { Files.delete(it) }
            }
        }
        File(root, "hub.json").writeText(selection.descriptor)
        task.ensureActive()
        Files.move(root.toPath(), dest.toPath(), ATOMIC_MOVE)
        File(dest, record).delete()
        return dest
    }
}
