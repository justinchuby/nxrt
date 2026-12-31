package ai.nxrt.consumer

import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.ConcurrencyLimiter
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
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/** Keep real calls in the minified APK so R8 has to preserve the JNI contract. */
class Check : Instrumentation() {
    private var replay: String? = null
    private var seconds = 0

    override fun onCreate(arguments: Bundle?) {
        replay = arguments?.getString("replay")
        seconds = arguments?.getString("window")?.toInt() ?: 0
        require(seconds in 0..30)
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

    private fun conditions(): JSONObject {
        val power = checkNotNull(targetContext.getSystemService(PowerManager::class.java))
        val thermal = if (Build.VERSION.SDK_INT < 29) "unavailable" else when (power.currentThermalStatus) {
            PowerManager.THERMAL_STATUS_NONE -> "none"
            PowerManager.THERMAL_STATUS_LIGHT -> "light"
            PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            PowerManager.THERMAL_STATUS_SEVERE -> "severe"
            PowerManager.THERMAL_STATUS_CRITICAL, PowerManager.THERMAL_STATUS_EMERGENCY,
            PowerManager.THERMAL_STATUS_SHUTDOWN -> "critical"
            else -> "unavailable"
        }
        val sample = JSONObject().put("thermal", thermal).put("lowPower", power.isPowerSaveMode)
        val rss = try {
            File("/proc/self/status").useLines { lines ->
                lines.firstOrNull { it.startsWith("VmRSS:") }?.substringAfter(':')?.trim()
                    ?.removeSuffix(" kB")?.trim()?.toLongOrNull()
            }
        } catch (_: java.io.IOException) { null } catch (_: SecurityException) { null }
        if (rss != null && rss in 1..(Long.MAX_VALUE / 1024)) sample.put("rss", rss * 1024)
        return sample
    }

    private fun sustain(config: String, recipe: String, route: String, checkedRun: () -> Long): String {
        val windows = JSONArray()
        val before = conditions()
        var endpoint = before
        for (index in 0 until 10) {
            if (endpoint.getString("thermal") == "critical") break
            val start = System.nanoTime()
            var count = 0L
            var mean = 0.0
            var m2 = 0.0
            var elapsed: Long
            do {
                val ns = checkedRun().toDouble()
                count++
                val delta = ns - mean
                mean += delta / count
                m2 += delta * (ns - mean)
                elapsed = System.nanoTime() - start
            } while (elapsed < seconds * 1_000_000_000L)
            endpoint = conditions()
            windows.put(JSONObject().put("elapsedNs", elapsed).put("checked", count).put("meanNs", mean)
                .put("stdDevNs", kotlin.math.sqrt(m2 / count)).put("after", endpoint))
        }
        val emulator = Build.HARDWARE in setOf("goldfish", "ranchu", "cutf_cvm") ||
            Build.PRODUCT.startsWith("sdk_gphone") || Build.PRODUCT.startsWith("aosp_cf_")
        return JSONObject().put("schema", "nxrt.sustained.v1").put("os", Build.VERSION.RELEASE)
            .put("environment", if (emulator) "emulator" else "unknown")
            .put("recipe", recipe)
            .put("windowSeconds", seconds).put("before", before).put("windows", windows).put("config", config)
            .put("runtime", Session.runtimeVersion).put("route", route).toString()
    }

    private fun compare(config: String, result: Bundle) {
        val fields = config.split("-")
        val (policy, limit, calls) = fields
        require(fields.size in 3..4 && policy in listOf("auto", "cpu"))
        val fixture = JSONObject(targetContext.assets.open("replay-case.json").bufferedReader().use { it.readText() })
        val recipe = fixture.getString("recipe")
        require(recipe == (fields.getOrNull(3) ?: "external") + "-zero-v1")
        val file = File(targetContext.cacheDir, if (fields.size == 4) "replay.onnx" else "external.nxrtpackage")
        targetContext.assets.open(file.name).use { input ->
            file.outputStream().use { input.copyTo(it) }
        }
        fun dims(name: String) = fixture.getJSONArray(name).let { values ->
            LongArray(values.length()) { values.getLong(it) }
        }
        val shape = dims("shape")
        val zeros = FloatArray(shape.fold(1) { n, d -> Math.multiplyExact(n, d.toInt()) })
        val inputs = mapOf(fixture.getString("input") to Tensor.floats(shape, zeros))
        val output = fixture.getString("output")
        val outputShape = dims("outputShape")
        val tolerance = fixture.getDouble("tolerance").toFloat()
        val expected = fixture.getJSONArray("expected").let { values ->
            FloatArray(values.length()) { values.getDouble(it).toFloat() }
        }
        val cpu = PlacementPolicy.Require(ExecutionDevice.CPU)
        val candidate = if (policy == "auto") PlacementPolicy.Automatic else cpu
        ConcurrencyLimiter(calls.toInt()).use { host ->
            val runs = mutableListOf("candidate" to candidate, "reference" to cpu)
            if (seconds > 0) runs.add("sustained" to candidate)
            for ((role, placement) in runs) {
                Session.open(file.absolutePath, diagnostics = true, maxLoadBytes = limit.toLong(),
                    placement = placement, admission = host).use { session ->
                    val route = session.preparationReport().routeSummary
                    fun checkedRun(): Long {
                        val y = session.run(inputs, listOf(output)).getValue(output)
                        check(y.shape.contentEquals(outputShape))
                        val values = y.toFloatArray()
                        check(values.size == expected.size && values.indices.all {
                            kotlin.math.abs(values[it] - expected[it]) <= tolerance
                        })
                        return checkNotNull(session.diagnostics().lastRunNanoseconds)
                    }
                    val samples = List(5) { checkedRun() }
                    if (role == "sustained") result.putString("nxrtSustained", sustain(config, recipe, route, ::checkedRun))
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

private fun diagnosticsComparison(path: String, host: ConcurrencyLimiter): JSONObject {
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
    return ConcurrencyLimiter(1).use { host ->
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
