package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubArtifact
import ai.nxrt.HubSelection
import ai.nxrt.Model
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Bind bundled workflow aliases to exact Hub paths. Only pins open local files. */
internal class CatalogFiles(private val folder: String, selection: HubSelection) {
    val aliases: Map<String, HubArtifact>
    val samples: List<HubArtifact>

    init {
        val data = checkNotNull(Stage::class.java.getResourceAsStream("/$folder/hub.json"))
        val manifest = data.bufferedReader().use { JSONObject(it.readText()) }
        val pins = selection.files.associateBy {
            val link = JSONObject(it.descriptor)
            require(!manifest.has("repository") || manifest.getString("repository") == link.getString("repository"))
            link.getString("filename")
        }
        require(pins.size == selection.files.size) { "Repeated Hub path in the example." }
        val files = manifest.getJSONObject("files")
        val audio = manifest.getJSONArray("samples")
        val names = files.keys().asSequence().associateWith { files.getString(it) }
        val paths = List(audio.length()) { audio.getString(it) }
        val all = names.values + paths
        require(all.size == pins.size && all.toSet() == pins.keys) {
            "Installed files do not match the workflow. Reinstall the complete example."
        }
        aliases = names.mapValues { pins.getValue(it.value) }
        samples = paths.map { pins.getValue(it) }
    }

    suspend fun <T> withModel(root: File, limit: Long, host: ConcurrencyLimiter,
                              body: suspend (Model) -> T): T = withContext(Dispatchers.IO) {
        Stage.withDocument("$folder/inference_metadata.json", open(root), limit, host, body = body)
    }

    fun open(root: File) = aliases.map { (name, pin) -> pin.open(root) to name }
}

/** Only app-owned workflow documents opt in to bundled resources. */
internal suspend fun <T> Context.withBundled(document: String, files: List<Pair<File, String>>,
                                            limit: Long, host: ConcurrencyLimiter,
                                            body: suspend (Model) -> T): T = withContext(Dispatchers.IO) {
    val data = checkNotNull(Stage::class.java.getResourceAsStream("/$document.assets.json"))
    val resources = data.bufferedReader().use { JSONObject(it.readText()) }
    val bundled = resources.keys().asSequence().associateWith { alias ->
        { assets.open(resources.getString(alias)) }
    }
    Stage.withDocument("$document.json", files, limit, host, bundled, body)
}

/** The SDK owns the worker and model. Keep staged files until native teardown has completed. */
internal object Stage {
    suspend fun <T> withModel(name: String, graph: File, maxLoadBytes: Long? = null,
                              admission: ConcurrencyLimiter? = null, sidecar: Pair<File, String>? = null,
                              body: suspend (Model) -> T): T {
        val leaf = if (graph.extension == "textproto") "model.onnx.textproto" else "model.onnx"
        return withDocument("$name/inference_metadata.json", listOfNotNull(graph to leaf, sidecar),
            maxLoadBytes, admission, body = body)
    }

    suspend fun <T> withDocument(document: String, files: List<Pair<File, String>>,
                                 maxLoadBytes: Long?, admission: ConcurrencyLimiter?,
                                 bundled: Map<String, () -> InputStream> = emptyMap(),
                                 body: suspend (Model) -> T): T = withContext(Dispatchers.IO) {
        val folder = Files.createTempDirectory("nxrt-workflow").toFile()
        try {
            fun target(leaf: String): java.nio.file.Path {
                require(leaf.isNotEmpty() && leaf != "." && leaf != ".." && File(leaf).name == leaf)
                return folder.resolve(leaf).toPath()
            }
            fun install(source: File, leaf: String) {
                val target = target(leaf)
                try {
                    Files.createLink(target, source.toPath())
                } catch (_: IOException) {
                    Files.copy(source.toPath(), target)
                }
            }
            val metadata = checkNotNull(Stage::class.java.getResourceAsStream("/$document")) {
                "Missing bundled workflow $document"
            }
            metadata.use { Files.copy(it, folder.resolve("inference_metadata.json").toPath()) }
            val input = "input.onnx.textproto"
            val directory = document.substringBeforeLast('/')
            Stage::class.java.getResourceAsStream("/$directory/$input")?.use {
                Files.copy(it, folder.resolve(input).toPath())
            }
            files.forEach { (file, name) -> install(file, name) }
            for ((name, open) in bundled) {
                open().use { Files.copy(it, target(name)) }
            }
            Model.withInspected(folder.absolutePath, maxLoadBytes, admission, block = body)
        } finally {
            folder.deleteRecursively()
        }
    }
}
