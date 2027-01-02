package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.NxrtException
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
        return DigitModel(JSONObject(json))
    }

    @Test fun invalidLocalFileIsRejected() {
        assumeNotNull(System.getenv("NXRT_MNIST_MODEL"))
        val model = entry()
        assertThrows(NxrtException::class.java) { model.artifact.open(temp.root) }
        model.artifact.file(temp.root).writeBytes(ByteArray(model.bytes))
        assertThrows(NxrtException::class.java) { model.artifact.open(temp.root) }
    }

    @Test fun classifyOfflineStroke() = runBlocking {
        val source = System.getenv("NXRT_MNIST_MODEL")
        assumeNotNull(source)
        val model = entry()
        if (source == "download") {
            val resolved = HubArtifact.resolve(model.repository, model.filename, model.bytes.toLong(), model.revision)
            assertEquals(model.artifact.url.toString(), resolved.url.toString())
            assertEquals(model.artifact.file(temp.root), resolved.file(temp.root))
            val cache = temp.newFolder("resume")
            val installed = resolved.download(temp.root, cache)
            val partial = checkNotNull(cache.listFiles()).single()
            partial.writeBytes(installed.readBytes().copyOf(1024))
            check(installed.delete())
            var position = -1L
            assertThrows(java.util.concurrent.CancellationException::class.java) {
                resolved.download(temp.root, cache, progress = { count, _ -> position = count }) {
                    if (position >= 0) throw java.util.concurrent.CancellationException()
                }
            }
            assertEquals(1024L, position)
            assertEquals(1024L, partial.length())
            check(!installed.exists())
            resolved.download(temp.root, cache)
            assertEquals(0L, partial.length())
        } else model.artifact.install(File(requireNotNull(source)), temp.root)
        val pixels = FloatArray(784)
        for (y in 4..23) for (x in 13..15) pixels[28 * y + x] = 1f
        val ranking = entry().classify(pixels, temp.root)
        assertEquals(1L, ranking.indices.first())
        assertEquals((0L..9L).toSet(), ranking.indices.toSet())
        assertEquals(1f, ranking.probabilities.sum(), 0.00001f)
        assertEquals(ranking.probabilities.sortedDescending(), ranking.probabilities.toList())
    }
}
