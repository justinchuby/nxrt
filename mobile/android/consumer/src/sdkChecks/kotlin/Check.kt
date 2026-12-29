package ai.nxrt.consumer

import ai.nxrt.HostAdmission
import ai.nxrt.Session
import ai.nxrt.Tensor
import ai.nxrt.smoke
import ai.nxrt.packagedGraphsSmoke
import ai.nxrt.historySmoke
import ai.nxrt.accumulatorSmoke
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/** Keep real calls in the minified APK so R8 has to preserve the JNI contract. */
class Check : Instrumentation() {
    override fun onCreate(arguments: Bundle?) {
        start()
    }

    override fun onStart() {
        val result = Bundle()
        val model = File(targetContext.cacheDir, "relu.onnx.textproto")
        val code = try {
            targetContext.assets.open(model.name).use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            result.putString("nxrtStartup", startup(model.absolutePath))
            smoke(model.absolutePath)
            targetContext.assets.open("integers.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            integerTensors(model.absolutePath)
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

private fun startup(path: String): String {
    val start = System.nanoTime()
    check(Session.runtimeVersion == BuildConfig.SDK_VERSION)
    return HostAdmission(1).use { host ->
        val initialized = System.nanoTime()
        val session = Session.open(path, diagnostics = true, admission = host)
        val loaded = System.nanoTime()
        val samples = LongArray(12)
        val feeds = mapOf("X" to Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f)))
        val fetches = listOf("Y")
        val expected = floatArrayOf(0f, 0f, 2f, 3f)
        var firstResult = 0L
        session.use { model ->
            for (index in samples.indices) {
                val before = System.nanoTime()
                val values = model.run(feeds, fetches).getValue("Y").toFloatArray()
                val after = System.nanoTime()
                check(values.contentEquals(expected)) { "Unexpected ReLU result at run $index" }
                if (index == 0) firstResult = after - start
                samples[index] = after - before
            }
            check(model.executionRegion(0).device == "cpu")
            check(model.diagnostics().successfulRuns == samples.size.toLong())
        }
        val reopen = System.nanoTime()
        Session.open(path, diagnostics = true, admission = host).use { second ->
            val reloaded = System.nanoTime()
            val again = second.run(feeds, fetches).getValue("Y").toFloatArray()
            val completed = System.nanoTime()
            check(again.contentEquals(expected)) { "Unexpected reopened ReLU result" }
            JSONObject().put("initNs", initialized - start).put("loadNs", loaded - initialized)
                .put("firstResultNs", firstResult).put("runsNs", JSONArray(samples))
                .put("reloadNs", reloaded - reopen).put("rerunNs", completed - reloaded).toString()
        }
    }
}

private fun integerTensors(path: String) {
    val index = Tensor.ints(longArrayOf(), intArrayOf(Int.MIN_VALUE))
    Session.open(path).use { session ->
        for (ids in listOf(longArrayOf(Long.MIN_VALUE, -1, 0, Long.MAX_VALUE), longArrayOf())) {
            val tokens = Tensor.longs(longArrayOf(ids.size.toLong()), ids)
            val outputs = session.run(mapOf("ids" to tokens, "index" to index), listOf("tokens", "position"))
            check(outputs.getValue("tokens").toLongArray().contentEquals(ids))
            val position = outputs.getValue("position")
            check(position.shape.isEmpty() && position.toIntArray().single() == Int.MIN_VALUE)
        }
    }
    for (shape in listOf(longArrayOf(0), longArrayOf(-1), longArrayOf(2), longArrayOf(Long.MAX_VALUE, Long.MAX_VALUE))) {
        check(runCatching { Tensor.longs(shape, longArrayOf(1)) }.exceptionOrNull() is IllegalArgumentException)
    }
    check(runCatching { index.toLongArray() }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Tensor(6, longArrayOf(), byteArrayOf(1)).toIntArray() }.exceptionOrNull() is IllegalArgumentException)
    check(runCatching { Tensor(1, longArrayOf(2), ByteArray(4)).toFloatArray() }.exceptionOrNull() is IllegalArgumentException)
}
