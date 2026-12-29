package ai.nxrt.playground

import ai.nxrt.HubArtifact
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.file.Files
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Test

class DownloadTest {
    @Test fun largeModelBudget() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = Files.createTempDirectory(context.cacheDir.toPath(), "budget").toFile()
        try {
            // Relu([1]) followed by a 64 MiB unknown protobuf field. Create a sparse suffix.
            val header = android.util.Base64.decode(
                "CAtCAhAdOjYKDAoBWBIBWSIEUmVsdRIEdGVzdFoPCgFYEgoKCAgBEgQKAggBYg8KAVkSCgoICAESBAoCCAGiBoCAgCA=",
                android.util.Base64.DEFAULT)
            val size = limit + header.size
            val digest = "d3768241330bf0ee9d34558c4c50d40aff347bb16c5f16a2eb6955ed259b2d16"
            val pin = HubArtifact(
                """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"large.onnx","bytes":$size,"sha256":"$digest"}""",
                size)
            val downloads = Downloads(directory)
            launch {
                cancel()
                downloads.install(pin, emptyList(), size) { _, _ -> }
            }.join()
            val item = downloads.list().single()
            val saved = item.files.single()
            val cache = File(item.root, ".transfers")
            check(cache.mkdir())
            java.io.RandomAccessFile(File(cache, saved.file(cache).name + ".$size.part"), "rw").use {
                it.write(header)
                it.setLength(size)
            }
            val denied = runCatching { downloads.install(saved, emptyList()) { _, _ -> } }.exceptionOrNull()
            check(denied is IllegalArgumentException && denied.message.orEmpty().contains("model limit"))
            val root = downloads.install(saved, emptyList(), size) { _, _ -> }
            val path = saved.open(root).absolutePath
            check(runCatching { ai.nxrt.Session.inspect(path, limit) }.isFailure)
            check(ai.nxrt.Session.inspect(path, size).irVersion == 11L)
            ai.nxrt.Session.open(path, maxLoadBytes = size).use { session ->
                val x = ai.nxrt.Tensor.floats(longArrayOf(1), floatArrayOf(-3f))
                check(session.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray().single() == 0f)
            }
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test fun resumeOffline() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = Files.createTempDirectory(context.cacheDir.toPath(), "downloads").toFile()
        try {
            fun pin(name: String, size: Int, hash: String) = HubArtifact(
                """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"$name","bytes":$size,"sha256":"$hash"}""",
                limit,
            )
            val model = pin("model.onnx", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            val tokenizer = pin("tokenizer.json", 2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a")
            launch {
                cancel()
                Downloads(directory).install(model, listOf(tokenizer)) { _, _ -> }
                error("Cancelled install was published")
            }.join()
            val store = Downloads(directory)
            val item = store.list().single()
            check(item.files.map { it.url.toString() } == listOf(model, tokenizer).map { it.url.toString() })
            val conflict = runCatching { store.install(model, emptyList()) { _, _ -> } }.exceptionOrNull()
            check(conflict is IllegalStateException && conflict.message.orEmpty().contains("download plan"))
            model.file(item.root).writeText("abc")
            val cache = File(item.root, ".transfers")
            check(cache.mkdir())
            File(cache, tokenizer.file(cache).name + ".2.part").writeText("{}")
            val result = store.install(item.files.first(), item.files.drop(1)) { _, _ -> }
            check(model.open(result).readText() == "abc" && tokenizer.open(result).readText() == "{}")
            check(store.list().isEmpty())
            check(item.root.mkdir())
            check(store.list().single().files.isEmpty())
            store.discard(item)
            check(!item.root.exists() && model.open(result).readText() == "abc")
        } finally {
            directory.deleteRecursively()
        }
    }
}
