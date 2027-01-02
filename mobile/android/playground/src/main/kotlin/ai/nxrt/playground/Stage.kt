package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.Model
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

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
