package ai.nxrt.consumer

import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.HostAdmission
import ai.nxrt.NxrtException
import ai.nxrt.Session
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelSource
import ai.nxrt.StagingPolicy
import ai.nxrt.ModelStore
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
    private var replay: String? = null

    override fun onCreate(arguments: Bundle?) {
        replay = arguments?.getString("replay")
        start()
    }

    // The first session and its graph file can both go away before the next stage.
    private fun imagePipeline(graph: File, result: Bundle) {
        fun open(asset: String, diagnostics: Boolean = false): Session {
            targetContext.assets.open(asset).use { input ->
                graph.outputStream().use { input.copyTo(it) }
            }
            return Session.open(graph.absolutePath, diagnostics = diagnostics)
        }
        val rgb = ByteArray(3 * 224 * 224)
        for (pixel in 0 until 224 * 224) {
            if (pixel % 224 < 112) rgb[3 * pixel] = 255.toByte()
            rgb[3 * pixel + 1] = 128.toByte()
        }
        val prepared = open("mobilenet_input.onnx.textproto", diagnostics = true).use {
            check(it.enableActivationMemoryPlan())
            val initial = it.diagnostics()
            check(initial.plannedActivationBytes == null && initial.successfulRuns == 0L)
            val output = it.run(mapOf("rgb" to Tensor(2, longArrayOf(1, 224, 224, 3), rgb)), listOf("input"))
            val plan = it.diagnostics()
            val bytes = checkNotNull(plan.plannedActivationBytes)
            check(bytes > 0 && plan.successfulRuns == 1L)
            result.putLong("imageActivationBytes", bytes)
            output
        }
        val image = prepared.getValue("input")
        check(image.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
        val pixels = image.toFloatArray()
        check(pixels[111] > 2 && pixels[112] < -2 && pixels[224] > 2)
        val means = open("image_mean.onnx.textproto").use {
            it.run(prepared, listOf("means")).getValue("means").toFloatArray()
        }
        val expected = floatArrayOf((0.5f - 0.485f) / 0.229f, (128 / 255f - 0.456f) / 0.224f, -0.406f / 0.225f)
        check(means.size == 3 && means.indices.all { kotlin.math.abs(means[it] - expected[it]) < 0.002f })
    }

    private fun compare(config: String, result: Bundle) {
        val (policy, limit, calls) = config.split("-")
        require(policy == "auto" || policy == "cpu")
        val file = File(targetContext.cacheDir, "external.nxrtpackage")
        targetContext.assets.open(file.name).use { input ->
            file.outputStream().use { input.copyTo(it) }
        }
        val inputs = mapOf("X" to Tensor.floats(longArrayOf(1), floatArrayOf(0f)))
        val cpu = PlacementPolicy.Require(ExecutionDevice.CPU)
        val candidate = if (policy == "auto") PlacementPolicy.Automatic else cpu
        HostAdmission(calls.toInt()).use { host ->
            for ((role, placement) in listOf("candidate" to candidate, "reference" to cpu)) {
                Session.open(file.absolutePath, diagnostics = true, maxLoadBytes = limit.toLong(),
                    placement = placement, admission = host).use { session ->
                    val route = session.preparationReport().routeSummary
                    val samples = List(5) {
                        val y = session.run(inputs, listOf("Y")).getValue("Y")
                        check(y.shape.contentEquals(longArrayOf(1)) && y.toFloatArray().single() == 2f)
                        checkNotNull(session.diagnostics().lastRunNanoseconds)
                    }
                    val warm = samples.drop(1).sorted()
                    val median = (warm[1] + warm[2]) / 2.0
                    result.putString(role, "$route ns $samples warm median $median")
                }
            }
        }
        result.putString("nxrtReplay", "passed")
    }

    override fun onStart() {
        replay?.let {
            val result = Bundle()
            compare(it, result)
            finish(Activity.RESULT_OK, result)
            return
        }
        val result = Bundle()
        val model = File(targetContext.cacheDir, "relu.onnx.textproto")
        val code = try {
            targetContext.assets.open(model.name).use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            result.putString("nxrtStartup", startup(model.absolutePath))
            val source: ModelSource = LocalFileSource(model)
            val copy = source.stage(targetContext.cacheDir, StagingPolicy(65536))
            try {
                check(copy.readBytes().contentEquals(model.readBytes()))
                check(!ModelStore.destination(targetContext.cacheDir).exists())
            } finally {
                copy.delete()
            }
            smoke(model.absolutePath)
            targetContext.assets.open("integers.onnx.textproto").use { input ->
                model.outputStream().use { input.copyTo(it) }
            }
            integerTensors(model.absolutePath)
            imagePipeline(model, result)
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

private fun diagnosticsComparison(path: String, host: HostAdmission): JSONObject {
    val feeds = mapOf("X" to Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f)))
    val fetches = listOf("Y")
    val expected = floatArrayOf(0f, 0f, 2f, 3f)
    val batchSize = 32
    fun batch(session: Session): Long {
        val start = System.nanoTime()
        repeat(batchSize) {
            val values = session.run(feeds, fetches).getValue("Y").toFloatArray()
            check(values.contentEquals(expected)) { "Unexpected ReLU result in diagnostics comparison" }
        }
        return System.nanoTime() - start
    }
    val off = LongArray(12)
    val on = LongArray(12)
    Session.open(path, admission = host).use { plain ->
        Session.open(path, diagnostics = true, admission = host).use { timed ->
            for (session in listOf(plain, timed)) {
                check(session.executionRegion(0).device == "cpu")
                batch(session)
            }
            for (pair in off.indices) {
                if (pair % 2 == 0) {
                    off[pair] = batch(plain)
                    on[pair] = batch(timed)
                } else {
                    on[pair] = batch(timed)
                    off[pair] = batch(plain)
                }
            }
            val failure = runCatching { plain.diagnostics() }.exceptionOrNull()
            check(failure is NxrtException && failure.message.orEmpty().contains("diagnostics disabled")) {
                "Default session must reject diagnostics. Got $failure"
            }
            check(timed.diagnostics().successfulRuns == (on.size + 1L) * batchSize)
        }
    }
    return JSONObject().put("batchSize", batchSize).put("offNs", JSONArray(off)).put("onNs", JSONArray(on))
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
        val record = Session.open(path, diagnostics = true, admission = host).use { second ->
            val reloaded = System.nanoTime()
            val again = second.run(feeds, fetches).getValue("Y").toFloatArray()
            val completed = System.nanoTime()
            check(again.contentEquals(expected)) { "Unexpected reopened ReLU result" }
            JSONObject().put("initNs", initialized - start).put("loadNs", loaded - initialized)
                .put("firstResultNs", firstResult).put("runsNs", JSONArray(samples))
                .put("reloadNs", reloaded - reopen).put("rerunNs", completed - reloaded)
        }
        record.put("diagnostics", diagnosticsComparison(path, host)).toString()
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
