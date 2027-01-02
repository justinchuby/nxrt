package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import ai.nxrt.HubInstaller
import ai.nxrt.HubSelection
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelStore
import kotlinx.coroutines.runBlocking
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
        val code = try {
            when (phase) {
                "install" -> {
                    check(directory.deleteRecursively() && directory.mkdir())
                    val assets = targetContext.assets
                    val data = assets.open("external.pin.json").bufferedReader().use { it.readText() }
                    val installer = HubInstaller(directory) {
                        LocalFileSource("external.nxrtpackage") { assets.open("external.nxrtpackage") }
                    }
                    runBlocking { installer.install(HubArtifact(data, 4096), budget = 4096) }
                }
                "reopen" -> check(directory.isDirectory)
                else -> error("Specify install or reopen")
            }
            val root = ModelStore.roots(directory).single()
            runBlocking {
                HubSelection.withInstalled(root, 4096) { files ->
                    Session.open(files.single().absolutePath).use { session ->
                        val input = Tensor.floats(longArrayOf(1), floatArrayOf(0f))
                        val output = session.run(mapOf("X" to input), listOf("Y")).getValue("Y")
                        check(output.toFloatArray().contentEquals(floatArrayOf(2f)))
                    }
                }
            }
            if (phase == "reopen") {
                ModelStore.remove(root)
                check(!root.exists())
            }
            result.putString("nxrtPackage", phase)
            Activity.RESULT_OK
        } catch (error: Throwable) {
            result.putString("failure", error.stackTraceToString())
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }
}
