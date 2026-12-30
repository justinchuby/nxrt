package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.Tensor
import ai.nxrt.Workflow
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.nio.file.Files

/** Assemble verified files. The Rust runtime interprets the bundled document. */
internal class Stage private constructor(val workflow: Workflow, private val directory: File) : Closeable {
    companion object {
        fun open(name: String, path: String, maxLoadBytes: Long? = null, admission: HostAdmission? = null,
                 feedback: Boolean = false, externalData: Pair<File, String>? = null): Stage {
            val graph = File(path)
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
                val metadata = checkNotNull(Stage::class.java.getResourceAsStream("/$name/inference_metadata.json")) {
                    "Missing bundled workflow $name"
                }
                metadata.use { Files.copy(it, folder.resolve("inference_metadata.json").toPath()) }
                install(graph, if (graph.extension == "textproto") "model.onnx.textproto" else "model.onnx")
                externalData?.let { install(it.first, it.second) }
                return Stage(Workflow.open(folder.absolutePath, feedback = feedback, maxLoadBytes = maxLoadBytes,
                    admission = admission), folder)
            } catch (error: Throwable) {
                folder.deleteRecursively()
                throw error
            }
        }
    }

    fun run(inputs: Map<String, Tensor>, outputs: List<String>) = workflow.run(inputs, outputs)

    override fun close() {
        workflow.close()
        directory.deleteRecursively()
    }
}
