package ai.nxrt.playground

import ai.nxrt.HubInstaller
import ai.nxrt.HubArtifact
import ai.nxrt.ModelSource
import ai.nxrt.StagingPolicy
import android.os.Bundle
import android.os.Process
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeTrue
import org.junit.Test

/** Only run via check-recovery.sh on an empty disposable emulator. */
class RecoveryTest {
    @Test fun transfer() = runBlocking {
        val phase = InstrumentationRegistry.getArguments().getString("recovery")
        assumeTrue(phase == "interrupt" || phase == "resume")
        val run = requireNotNull(InstrumentationRegistry.getArguments().getString("recoveryId"))
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = context.noBackupFilesDir
        check(root.listFiles()!!.none { it.name.startsWith("ModelLab") })
        val downloads = HubInstaller(root)
        val pin = HubArtifact(context.assets.open("nemo.json").bufferedReader().use { it.readText() }, limit)
        if (phase == "interrupt") {
            check(downloads.list().isEmpty())
            downloads.install(pin, emptyList()) { done, total ->
                if (done in 1048576L until total) Process.killProcess(Process.myPid())
            }
            error("Transfer completed without interruption")
        }
        val item = downloads.list().single()
        val saved = item.files.single()
        check(saved.descriptor == pin.descriptor)
        val partial = File(item.root, ".transfers").listFiles()!!.single()
        val offset = partial.length()
        check(offset in 1048576L until pin.bytes)
        var first = true
        var restarted = false
        // The UI relay starts at zero and coalesces updates. Observe the
        // real transfer before the relay so a 200 restart cannot be lost.
        val monitored = HubInstaller(root) { artifact ->
            object : ModelSource by artifact {
                override fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit,
                                   checkCancelled: () -> Unit): File =
                    artifact.stage(directory, policy, { done, total ->
                        check(total == pin.bytes)
                        if (first) check(done == offset)
                        first = false
                        if (done < offset) restarted = true
                        progress(done, total)
                    }, checkCancelled)
            }
        }
        val result = monitored.install(saved, emptyList()) { _, _ -> }
        check(!first && downloads.list().isEmpty())
        check(!File(result, ".transfers").exists() && !File(result, "download.json").exists())
        check(pin.open(result).length() == pin.bytes)
        File(result, "recovery-test").writeText(run)
        InstrumentationRegistry.getInstrumentation().sendStatus(2, Bundle().apply {
            putString("retained", "$offset/${pin.bytes}")
            putString("fullRestart", restarted.toString())
        })
    }
}
