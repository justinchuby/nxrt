package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.NxrtException
import java.io.File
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
        assumeNotNull(System.getenv("NXRT_MNIST_MODEL"))
        val model = entry()
        assertThrows(NxrtException::class.java) { model.checkLocal() }
        model.file.writeBytes(ByteArray(model.bytes))
        assertThrows(NxrtException::class.java) { model.checkLocal() }
    }

    @Test fun classifyOfflineStroke() {
        val source = System.getenv("NXRT_MNIST_MODEL")
        assumeNotNull(source)
        val model = entry()
        if (source == "download") {
            val resolved = HubArtifact.resolve(model.repository, model.filename, model.bytes.toLong(), model.revision)
            assertEquals(model.artifact.url.toString(), resolved.url.toString())
            assertEquals(model.file, resolved.file(temp.root))
            resolved.download(temp.root)
        } else model.artifact.install(File(requireNotNull(source)), temp.root)
        val pixels = FloatArray(784)
        for (y in 4..23) for (x in 13..15) pixels[28 * y + x] = 1f
        assertEquals(1, entry().classify(pixels))
    }
}
