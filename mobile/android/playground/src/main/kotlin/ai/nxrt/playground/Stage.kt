package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.Model
import ai.nxrt.Tensor
import ai.nxrt.Workflow
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.file.Files

/** Assemble verified files. The Rust runtime interprets the bundled document. */
internal class Stage private constructor(
    private val owner: Closeable,
    private val directory: File,
    private val invoke: (Map<String, Tensor>, List<String>) -> Map<String, Tensor>
) : Closeable {
    enum class Execution { TENSORS, PRIVATE_NODES, FEEDBACK }

    val workflow: Workflow get() = checkNotNull(owner as? Workflow) {
        "This stage has no decoder state. Load a feedback workflow to reset or inspect it."
    }

    companion object {
        fun assemble(document: String, files: List<Pair<File, String>>): File {
            val folder = Files.createTempDirectory("nxrt-workflow").toFile()
            try {
                fun install(source: File, leaf: String) {
                    require(leaf.isNotEmpty() && leaf != "." && leaf != ".." && File(leaf).name == leaf)
                    val target = folder.resolve(leaf).toPath()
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
                return folder
            } catch (error: Throwable) {
                folder.deleteRecursively()
                throw error
            }
        }

        inline fun <T> withModel(name: String, graph: File, maxLoadBytes: Long? = null,
                                 admission: ConcurrencyLimiter? = null, sidecar: Pair<File, String>? = null,
                                 body: (Model) -> T): T {
            val folder = assemble("$name/inference_metadata.json", listOfNotNull(graph to "model.onnx", sidecar))
            try {
                return Model.inspect(folder.absolutePath, maxLoadBytes, admission).use(body)
            } finally {
                folder.deleteRecursively()
            }
        }

        fun open(name: String, path: String, maxLoadBytes: Long? = null, admission: ConcurrencyLimiter? = null,
                 execution: Stage.Execution = Stage.Execution.TENSORS, externalData: Pair<File, String>? = null): Stage {
            val graph = File(path)
            val leaf = if (graph.extension == "textproto") "model.onnx.textproto" else "model.onnx"
            val folder = assemble("$name/inference_metadata.json", listOfNotNull(graph to leaf, externalData))
            try {
                if (execution != Execution.TENSORS) {
                    val session = Workflow.open(folder.absolutePath, feedback = execution == Execution.FEEDBACK,
                        maxLoadBytes = maxLoadBytes, admission = admission)
                    return Stage(session, folder, session::run)
                }
                val model = Model.inspect(folder.absolutePath, maxLoadBytes, admission)
                try {
                    return Stage(model, folder, model.prepareTensors()::run)
                } catch (error: Throwable) {
                    model.close()
                    throw error
                }
            } catch (error: Throwable) {
                folder.deleteRecursively()
                throw error
            }
        }
    }

    fun run(inputs: Map<String, Tensor>, outputs: List<String>) = invoke(inputs, outputs)

    override fun close() {
        owner.close()
        directory.deleteRecursively()
    }
}
