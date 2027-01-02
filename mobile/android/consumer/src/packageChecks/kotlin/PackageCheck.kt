package ai.nxrt.consumer

import ai.nxrt.HubArtifact
import ai.nxrt.HubInstaller
import ai.nxrt.HubSelection
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelStore
import kotlinx.coroutines.runBlocking
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import java.io.File

/** Each phase runs in a separate process. Only install may read bundled assets. */
class PackageCheck : Instrumentation() {
    private var fixture: String? = null
    private var phase: String? = null

    override fun onCreate(arguments: Bundle?) {
        fixture = arguments?.getString("fixture")
        phase = arguments?.getString("phase")
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val directory = File(targetContext.filesDir, "package-check")
        val code = try {
            when (phase) {
                "install" -> {
                    val name = requireNotNull(fixture)
                    require(name in setOf("external", "chat", "generation", "completion", "dual"))
                    check(directory.deleteRecursively() && directory.mkdir())
                    val assets = targetContext.assets
                    val data = assets.open("$name.pin.json").bufferedReader().use { it.readText() }
                    val installer = HubInstaller(directory) {
                        LocalFileSource("$name.nxrtpackage") { assets.open("$name.nxrtpackage") }
                    }
                    runBlocking { installer.install(HubArtifact(data, 65536), budget = 65536) }
                }
                "reopen" -> check(fixture == null && directory.isDirectory)
                else -> error("Specify install or reopen")
            }
            val root = ModelStore.roots(directory).single()
            val mode = runBlocking {
                HubSelection.withInstalled(root, 65536) { files ->
                    checkInstalled(files.single())
                }
            }
            if (phase == "reopen") {
                ModelStore.remove(root)
                check(!root.exists())
            }
            result.putString("nxrtMode", mode)
            result.putString("nxrtPackage", phase)
            Activity.RESULT_OK
        } catch (error: Throwable) {
            result.putString("failure", error.stackTraceToString())
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }
}
