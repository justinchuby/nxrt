package ai.nxrt.playground

import ai.nxrt.Session
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test

class TensorEditorTest {
    @Test fun imageInput() = kotlinx.coroutines.runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = context.photo(null)
        val rgb = bitmap.input().data
        val tensor = ai.nxrt.HostAdmission(1).use { host -> context.normalized(bitmap, host) }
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
                val inputs = feeds(source, plan, edits, sizes)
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
