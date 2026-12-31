package ai.nxrt.playground

import ai.nxrt.Session
import ai.nxrt.inputPayloadChange
import ai.nxrt.tensorPayload
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test

class TensorEditorTest {
    @Test fun contextGrowth() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("attention", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("attention.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            val signature = Session.inspect(file.absolutePath).signature
            val past = checkNotNull(signature.inputs.single { it.name == "pk" }.shape)[2]
            val names = setOf("pk", "pv")
            val growth = signature.inputPayloadChange(names, mapOf(past to 0L), mapOf(past to 131072L))
            check(growth.before.inputBytes == 0L && growth.after.inputBytes == 2097152L)
            check(growth.deltaBytes == 2097152L)
            check(signature.inputPayloadChange(names, mapOf(past to 16L), mapOf(past to 8L)).deltaBytes == -128L)
            val unknown = signature.inputPayloadChange(names, emptyMap(), mapOf(past to Long.MAX_VALUE))
            check(unknown.before.inputs.first().unknown == ai.nxrt.TensorPayload.Unknown.Dimension)
            check(unknown.after.inputs.first().unknown == ai.nxrt.TensorPayload.Unknown.Overflow)
            check(unknown.deltaBytes == null)
            check(runCatching { signature.inputPayloadChange(emptySet(), emptyMap(), emptyMap()) }.isFailure)
            check(runCatching { signature.inputPayloadChange(setOf("pk", "absent"), emptyMap(), emptyMap()) }.isFailure)
        } finally {
            file.delete()
        }
    }

    @Test fun imageInput() = kotlinx.coroutines.runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = context.photo(null)
        val rgb = bitmap.input().data
        val tensor = ai.nxrt.ConcurrencyLimiter(1).use { host -> context.normalized(bitmap, host) }
        check(tensor.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
        val values = tensor.toFloatArray()
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        for (pixel in listOf(0, 25144, 50175)) {
            for (channel in 0..2) {
                val unit = (rgb[pixel * 3 + channel].toInt() and 255) / 255f
                val actual = values[channel * 224 * 224 + pixel]
                check(kotlin.math.abs(actual - (unit - mean[channel]) / std[channel]) < 1e-5f)
            }
        }
    }

    @Test fun packedPayloadDeclarations() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("payload", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("payload.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            val signature = Session.inspect(file.absolutePath).signature
            val payload = signature.tensorPayload()
            check(payload.inputBytes == null && payload.outputBytes == 4L)
            check(payload.inputs.map { it.bytes } == listOf(2L, 3L, 4L, 0L, null, null))
            check(payload.inputs[4].unknown == ai.nxrt.TensorPayload.Unknown.ElementType)
            check(payload.inputs[5].unknown == ai.nxrt.TensorPayload.Unknown.Rank)
            check(signature.tensorPayload(includeInitializers = true).inputs.first().bytes == 4L)
        } finally {
            file.delete()
        }
    }

    @Test fun mixedFeeds() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("typed", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("typed.onnx.textproto").use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
            val source = Session.inspect(file.absolutePath).signature
            check(editorSymbols(source) == listOf(-1L, -2L, -3L))
            Session.open(file.absolutePath).use { session ->
                val plan = session.signature()
                val sizes = mapOf(-1L to "1", -2L to "2", -3L to "3")
                val edits = mapOf("ids" to "9007199254740993, -2", "mask" to "true, 0", "lengths" to "2",
                    "image" to "255, 1, 2, 3, 4, 5", "delta" to "-128", "gain" to "1.25")
                val estimate = source.tensorPayload(sizes.mapValues { it.value.toLong() })
                check(source.tensorPayload().inputBytes == null)
                check(source.tensorPayload(mapOf(-1L to Long.MAX_VALUE, -2L to 2L)).inputBytes == null)
                check(runCatching { source.tensorPayload(mapOf(-1L to -1L)) }.isFailure)
                check(runCatching { source.tensorPayload(mapOf(-99L to 1L)) }.isFailure)
                check(!editorPayload(source, sizes).blocked)
                check(editorPayload(source, mapOf(-1L to "1000000")).blocked)
                check(editorPayload(source, mapOf(-1L to "")).blocked)
                check(source.tensorPayload(mapOf(-1L to 1L, -2L to 0L, -3L to 3L)).inputBytes == 15L)
                val inputs = feeds(source, plan, edits, sizes)
                check(estimate.inputBytes == inputs.values.sumOf { it.data.size.toLong() })
                check(inputs.getValue("ids").shape.contentEquals(longArrayOf(1, 2)))
                check(inputs.getValue("mask").shape.contentEquals(longArrayOf(1, 2)))
                check(inputs.getValue("image").shape.contentEquals(longArrayOf(3, 2)))
                check(inputs.getValue("gain").shape.isEmpty())
                val port = source.inputs.single { it.name == "image" }
                check(MediaInput.forPort(port) == null)
                val feed = MediaFeed(port, ai.nxrt.Tensor(2, longArrayOf(3, 2), ByteArray(6) { 42 }))
                check(feed.sizes == mapOf(-3L to "3"))
                val mixed = feeds(source, plan, edits, sizes, feed)
                check(mixed.getValue("ids").data.contentEquals(inputs.getValue("ids").data))
                check(mixed.getValue("image").data.contentEquals(feed.tensor.data))
                check(runCatching { feeds(source, plan, edits, sizes + (-3L to "2"), feed) }.isFailure)
                check(runCatching { MediaFeed(port, ai.nxrt.Tensor(2, longArrayOf(3, 1), ByteArray(3))) }.isFailure)
                val outputs = session.run(inputs, plan.outputs.map { it.name })
                check(estimate.outputBytes == outputs.values.sumOf { it.data.size.toLong() })
                for ((name, input) in inputs) {
                    val output = outputs.getValue("out_$name")
                    check(output.dtype == input.dtype && output.data.contentEquals(input.data))
                    val expected = if (name == "mask") "true, false" else edits.getValue(name)
                    check(EditorType.from(output.dtype)?.preview(output.data) == expected)
                }
                for ((name, bad) in mapOf("ids" to "1", "mask" to "1, 2", "lengths" to "2147483648",
                    "image" to "-1, 0, 1, 2, 3, 4", "delta" to "128", "gain" to "nan")) {
                    check(runCatching { feeds(source, plan, mapOf(name to bad), sizes) }.isFailure)
                }
                check(runCatching { feeds(source, plan, emptyMap(), mapOf(-1L to "1000000")) }.isFailure)
                check(runCatching { feeds(source, plan, emptyMap(), mapOf(-2L to "-1")) }.isFailure)
                check(feeds(source, plan, emptyMap(), mapOf(-2L to "0")).getValue("ids").data.isEmpty())
            }
        } finally {
            file.delete()
        }
    }
}
