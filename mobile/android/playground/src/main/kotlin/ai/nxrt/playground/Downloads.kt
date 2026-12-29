package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.HubSelection
import ai.nxrt.StagingPolicy
import android.os.StatFs
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import org.json.JSONArray

/** One private staging directory per pinned URL. Only the final rename publishes a model. */
internal class Downloads(private val directory: File) {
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
        private val active = ConcurrentHashMap.newKeySet<File>()
    }

    data class Item(val root: File, val files: List<HubArtifact>)

    private fun stage(pin: HubArtifact): File {
        val hash = MessageDigest.getInstance("SHA-256").digest(pin.url.toString().encodeToByteArray())
        return File(directory, "HubDownload-" + hash.joinToString("") { "%02x".format(it) })
    }

    private fun read(root: File): List<HubArtifact> {
        val file = File(root, record)
        check(!Files.isSymbolicLink(file.toPath()) && file.isFile && file.length() in 1..131072L)
        val json = JSONArray(file.readText())
        check(json.length() in 1..2)
        val files = List(json.length()) { HubArtifact(json.getString(it), ceiling) }
        checkBudget(files, ceiling)
        check(stage(files.first()) == root)
        return HubSelection(files.first(), files.drop(1), ceiling).files
    }

    fun list() = checkNotNull(directory.listFiles()) { "Cannot list unfinished downloads." }
        .filter { names.matches(it.name) && it.isDirectory && !Files.isSymbolicLink(it.toPath()) }
        .sortedBy { it.name }
        .map { Item(it, runCatching { read(it) }.getOrDefault(emptyList())) }

    fun discard(item: Item) {
        check(active.add(item.root)) { "This download is active." }
        try {
            check(list().any { it.root == item.root } && item.root.deleteRecursively()) {
                "Could not remove this download."
            }
        } finally {
            active.remove(item.root)
        }
    }

    suspend fun install(pin: HubArtifact, companions: List<HubArtifact>, budget: Long = limit, progress: (Long, Long) -> Unit): File {
        val files = listOf(pin) + companions
        require(files.size <= 2)
        checkBudget(files, budget)
        val selection = HubSelection(pin, companions, budget)
        val dest = File(directory, "ModelLab-${UUID.randomUUID()}")
        return ModelFiles.reserving(dest, selection.bytes) {
            transfer(selection, dest, progress)
        }
    }

    private suspend fun transfer(selection: HubSelection, dest: File,
                                 progress: (Long, Long) -> Unit): File {
        val files = selection.files
        val root = stage(files.first())
        check(active.add(root)) { "This download is already active." }
        try {
            val descriptors = files.map { it.descriptor }
            if (root.exists()) {
                check(!Files.isSymbolicLink(root.toPath()) &&
                    runCatching { read(root).map { it.descriptor } }.getOrNull() == descriptors) {
                    "Different or unreadable download plan. Resume or discard the saved download first."
                }
            } else {
                Files.createDirectory(root.toPath())
                val temp = File(root, "plan.tmp")
                temp.writeText(JSONArray(descriptors).toString())
                Files.move(temp.toPath(), File(root, record).toPath(), ATOMIC_MOVE)
            }
            val task = currentCoroutineContext()
            val total = files.sumOf { it.bytes }
            var completed = 0L
            for (artifact in files) {
                task.ensureActive()
                if (runCatching { artifact.open(root) }.isFailure) {
                    val free = runCatching { StatFs(root.path).availableBytes }.getOrNull()
                    artifact.stage(root, StagingPolicy(artifact.bytes, free), progress = { received, _ ->
                        progress(completed + received, total)
                    }) { task.ensureActive() }
                }
                completed += artifact.bytes
                progress(completed, total)
            }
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
        } finally {
            active.remove(root)
        }
    }
}
