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
