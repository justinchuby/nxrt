package ai.nxrt.playground

import java.io.File
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assume.assumeNotNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class DigitModelTest {
    @get:Rule val temp = TemporaryFolder()

    private fun entry(): DigitModel {
        val json = File("../../catalog/mnist.json").readText()
        return DigitModel(JSONObject(json), temp.root)
    }

    @Test fun invalidLocalFileIsRejected() {
        val model = entry()
        assertThrows(IllegalStateException::class.java) { model.checkLocal() }
        model.file.writeBytes(ByteArray(model.bytes))
        assertThrows(IllegalStateException::class.java) { model.checkLocal() }
    }

    @Test fun classifyOfflineStroke() {
        val source = System.getenv("NXRT_MNIST_MODEL")
        assumeNotNull(source)
        val model = entry()
        if (source == "download") runBlocking { model.download() }
        else File(requireNotNull(source)).copyTo(model.file)
        val pixels = FloatArray(784)
        for (y in 4..23) for (x in 13..15) pixels[28 * y + x] = 1f
        assertEquals(1, entry().classify(pixels))
    }
}
