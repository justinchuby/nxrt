package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import android.content.Context

fun checkVariant(context: Context) {
    val pin = context.assets.open("mnist.json").bufferedReader().use { it.readText() }
    val model = HubArtifact(pin, 1_000_000)
    check(model.inspectInstall().shortfallBytes == null)
    check(model.inspectInstall(0).shortfallBytes == 2 * model.bytes)
    check(model.inspectInstall(2 * model.bytes).shortfallBytes == 0L)
    check(model.url.host == "huggingface.co" && model.file(context.filesDir).extension == "onnx")
}
