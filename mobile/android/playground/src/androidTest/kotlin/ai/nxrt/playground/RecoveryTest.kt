package ai.nxrt.playground

import ai.nxrt.HubArtifact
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
        val downloads = Downloads(root)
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
        val result = downloads.install(saved, emptyList()) { done, total ->
            check(total == pin.bytes)
            if (first) check(done == offset)
            first = false
            if (done < offset) restarted = true
        }
        check(!first && downloads.list().isEmpty())
        check(pin.open(result).length() == pin.bytes)
        File(result, "recovery-test").writeText(run)
        InstrumentationRegistry.getInstrumentation().sendStatus(2, Bundle().apply {
            putString("retained", "$offset/${pin.bytes}")
            putString("fullRestart", restarted.toString())
        })
    }
}
