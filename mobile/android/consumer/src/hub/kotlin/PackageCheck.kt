package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import java.io.File

/** Each phase runs in a separate process. Only install may read bundled assets. */
class PackageCheck : Instrumentation() {
    private var phase: String? = null

    override fun onCreate(arguments: Bundle?) {
        phase = arguments?.getString("phase")
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val directory = File(targetContext.filesDir, "package-check")
        val descriptor = File(directory, "pin.json")
        val code = try {
            when (phase) {
                "install" -> {
                    check(directory.deleteRecursively() && directory.mkdir())
                    val assets = targetContext.assets
                    val data = assets.open("external.pin.json").bufferedReader().use { it.readText() }
                    val transfer = File(directory, "transfer")
                    assets.open("external.nxrtpackage").use { input ->
                        transfer.outputStream().use { input.copyTo(it) }
                    }
                    HubArtifact(data, 4096).install(transfer, directory)
                    check(transfer.delete())
                    descriptor.writeText(data)
                }
                "reopen" -> check(descriptor.isFile)
                else -> error("Specify install or reopen")
            }
            val archive = HubArtifact(descriptor.readText(), 4096).open(directory)
            Session.open(archive.absolutePath).use { session ->
                val input = Tensor.floats(longArrayOf(1), floatArrayOf(0f))
                val output = session.run(mapOf("X" to input), listOf("Y")).getValue("Y")
                check(output.toFloatArray().contentEquals(floatArrayOf(2f)))
            }
            if (phase == "reopen") check(directory.deleteRecursively())
            result.putString("nxrtPackage", phase)
            Activity.RESULT_OK
        } catch (error: Throwable) {
            result.putString("failure", error.stackTraceToString())
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }
}
