package ai.nxrt.consumer

import ai.nxrt.Session
import ai.nxrt.smoke
import ai.nxrt.packagedGraphsSmoke
import ai.nxrt.historySmoke
import ai.nxrt.accumulatorSmoke
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import java.io.File

/** Keep real calls in the minified APK so R8 has to preserve the JNI contract. */
class Check : Instrumentation() {
    override fun onCreate(arguments: Bundle?) {
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val model = File(targetContext.cacheDir, "relu.onnx.textproto")
        val code = try {
            check(Session.runtimeVersion == BuildConfig.SDK_VERSION)
            targetContext.assets.open(model.name).use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            smoke(model.absolutePath)
            targetContext.assets.open("history.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            historySmoke(model.absolutePath)
            targetContext.assets.open("accumulator.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            accumulatorSmoke(model.absolutePath)
            packagedGraphsSmoke(targetContext.cacheDir) { targetContext.assets.open(it) }
            checkVariant(targetContext)
            result.putString("nxrt", "passed")
            Activity.RESULT_OK
        } catch (error: Throwable) {
            result.putString("failure", error.stackTraceToString())
            Activity.RESULT_CANCELED
        } finally {
            model.delete()
        }
        finish(code, result)
    }
}
