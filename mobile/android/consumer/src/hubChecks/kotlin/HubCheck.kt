package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import ai.nxrt.HubGroup
import ai.nxrt.HubSelection
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import org.json.JSONArray
import org.json.JSONObject

fun checkHub(context: Context) {
    val link = ai.nxrt.HubFileLink.parse("https://huggingface.co/org/model/blob/main/a%20b.onnx")
    check(link == ai.nxrt.HubFileLink("org/model", "main", "a b.onnx"))
    check(runCatching { ai.nxrt.HubFileLink.parse("https://example.org/file") }.isFailure)
    val pin = context.assets.open("mnist.json").bufferedReader().use { it.readText() }
    val model = HubArtifact(pin, 1_000_000)
    check(model.notice == null)
    check(model.inspectInstall().shortfallBytes == null)
    check(model.inspectInstall(0).shortfallBytes == 2 * model.bytes)
    check(model.inspectInstall(2 * model.bytes).shortfallBytes == 0L)
    check(model.url.host == "huggingface.co" && model.file(context.filesDir).extension == "onnx")
    val directory = Files.createTempDirectory(context.cacheDir.toPath(), "external").toFile()
    try {
        checkExternal(context, directory)
    } finally {
        directory.deleteRecursively()
    }
}

private fun checkExternal(context: Context, directory: File) {
    val graph = File(directory, "graph")
    graph.writeBytes(context.assets.open("external.onnx.textproto").use { it.readBytes() })
    val weights = File(directory, "transfer")
    weights.writeBytes(byteArrayOf(0, 0, 0, 0, 0, 0, 0, 64))
    val revision = "a".repeat(40)
    val siblings = JSONArray()
    fun record(name: String, file: File): String {
        val hash = MessageDigest.getInstance("SHA-256").digest(file.readBytes()).joinToString("") { "%02x".format(it) }
        val lfs = JSONObject().put("sha256", hash).put("size", file.length())
        siblings.put(JSONObject().put("rfilename", name).put("size", file.length()).put("lfs", lfs))
        return JSONObject().put("repository", "org/demo").put("revision", revision).put("filename", name)
            .put("bytes", file.length()).put("sha256", hash).toString()
    }
    val archive = File(directory, "package-transfer")
    archive.writeBytes(context.assets.open("external.nxrtpackage").use { it.readBytes() })
    val descriptor = record("nested/model.nxrtpackage", archive)
    HubArtifact(descriptor, 4096).install(archive, directory)
    val installed = HubArtifact(descriptor, 4096).open(directory)
    check(installed.extension == "nxrtpackage")
    Session.open(installed.absolutePath).use { session ->
        val input = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
        check(session.run(mapOf("X" to input), listOf("Y")).getValue("Y").toFloatArray().single() == 5f)
    }
    val entry = HubArtifact(record("dir/model.onnx.textproto", graph), 4096)
    record("dir/weights/w.bin", weights)
    val listing = JSONObject().put("sha", revision).put("siblings", siblings).toString().encodeToByteArray()
    entry.install(graph, directory)
    val plan = HubGroup.plan(entry, directory, listing, 4096)
    check(plan.downloadBytes == 8L && plan.additionalPeakBytes == entry.bytes + 16)
    check(runCatching { plan.publish(directory) }.isFailure)
    plan.files.single().install(weights, directory)
    val selection = HubSelection(entry, plan.files, 4096)
    check(HubSelection.restore(selection.descriptor, 4096).open(directory) ==
        selection.files.map { it.file(directory) })
    plan.publish(directory)
    val path = HubGroup.open(plan.descriptor, directory, 4096)
    Session.open(path.absolutePath).use { session ->
        val input = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
        val output = session.run(mapOf("X" to input), listOf("Y")).getValue("Y")
        check(output.toFloatArray().single() == 5f)
    }
}
