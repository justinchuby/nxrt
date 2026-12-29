package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import android.content.Context

fun checkHub(context: Context) {
    val link = ai.nxrt.HubFileLink.parse("https://huggingface.co/org/model/blob/main/a%20b.onnx")
    check(link == ai.nxrt.HubFileLink("org/model", "main", "a b.onnx"))
    check(runCatching { ai.nxrt.HubFileLink.parse("https://example.org/file") }.isFailure)
    val pin = context.assets.open("mnist.json").bufferedReader().use { it.readText() }
    val model = HubArtifact(pin, 1_000_000)
    check(model.inspectInstall().shortfallBytes == null)
    check(model.inspectInstall(0).shortfallBytes == 2 * model.bytes)
    check(model.inspectInstall(2 * model.bytes).shortfallBytes == 0L)
    check(model.url.host == "huggingface.co" && model.file(context.filesDir).extension == "onnx")
}
