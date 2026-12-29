package ai.nxrt

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.net.URL
import java.security.cert.Certificate
import java.util.UUID
import javax.net.ssl.HttpsURLConnection
import org.junit.Assert.*
import org.junit.Test

// Per-request transport fixture. Exercise real JNI and disk publication without a network.
private class Fixture(url: URL) : HttpsURLConnection(url) {
    private val name = url.path.substringAfterLast('/').removeSuffix(".onnx")
    private val body = when (name) {
        "partial" -> "a"
        "corrupt" -> "bad"
        "preview", "wrong", "encoded", "tail", "stale" -> "bc"
        "short" -> "b"
        "extra", "full" -> "abc"
        "ignored" -> "abc"
        else -> "large private error body"
    }

    override fun getResponseCode(): Int {
        assertFalse(instanceFollowRedirects)
        assertEquals("identity", getRequestProperty("Accept-Encoding"))
        if (name == "tail" || name == "ignored") assertEquals("bytes=1-", getRequestProperty("Range"))
        return when (name) {
            "previewRedirect" -> 302
            "preview", "short", "extra", "full", "encoded", "wrong" -> {
                assertEquals("bytes=1-2", getRequestProperty("Range"))
                if (name == "full") 200 else 206
            }
            "partial", "corrupt", "ignored" -> 200
            "tail", "stale" -> 206
            "loop", "downgrade", "redirect" -> 302
            "401", "403", "429" -> name.toInt()
            else -> throw AssertionError("Unexpected fixture request")
        }
    }

    override fun getHeaderField(key: String?): String? = when (key) {
        "Content-Range" -> when (name) {
            "wrong" -> "bytes 1-2/4"
            "preview", "short", "extra", "encoded", "tail" -> "bytes 1-2/3"
            "stale" -> "bytes 0-1/3"
            else -> null
        }
        "Location" -> when (name) {
            "previewRedirect" -> "https://cdn.invalid/preview.onnx"
            "loop" -> "loop.onnx"
            "downgrade" -> "http://cdn.invalid/tail"
            else -> "https://cdn.invalid/tail"
        }
        else -> null
    }

    override fun getContentEncoding(): String? = if (name == "encoded") "gzip" else null
    override fun getContentLengthLong() = body.length.toLong()
    override fun getInputStream() = body.byteInputStream()
    override fun disconnect() {}
    override fun connect() {}
    override fun usingProxy() = false
    override fun getCipherSuite() = "fixture"
    override fun getLocalCertificates() = emptyArray<Certificate>()
    override fun getServerCertificates() = emptyArray<Certificate>()
}

class HubHttpTest {
    private fun pin(name: String): HubArtifact {
        val digest = if (name == "old") "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4"
            else "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        return HubArtifact("""{"repository":"org/demo","filename":"$name.onnx",
            "revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","bytes":3,"sha256":"$digest"}""", 3)
    }

    @Test fun boundedPreview() {
        fun read(name: String) = pin(name).previewWithConnection(2, {}) { Fixture(it) }
        assertArrayEquals("bc".encodeToByteArray(), read("previewRedirect"))
        for (name in listOf("full", "short", "extra", "wrong", "encoded", "loop", "downgrade")) {
            assertThrows(Exception::class.java) { read(name) }
        }
    }

    @Test fun resumeOnlyMatchingResponses() {
        val root = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, UUID.randomUUID().toString())
        check(root.mkdir())
        try {
            val old = pin("old")
            old.install(File(root, "seed").apply { writeText("old") }, root)
            fun download(name: String) = pin(name).downloadWithConnection(root) {
                assertEquals("https", it.protocol)
                Fixture(it)
            }
            for (name in listOf("corrupt", "partial", "401", "403", "429", "stale", "downgrade", "loop")) {
                val failure = assertThrows(Exception::class.java) { download(name) }
                val message = failure.message.orEmpty()
                if (name.toIntOrNull() != null) assertTrue(message, message.contains("HTTP $name"))
                assertFalse(message.contains("private"))
                assertFalse(pin(name).file(root).exists())
                assertEquals("old", old.open(root).readText())
            }
            val retry = pin("redirect")
            val rejected = assertThrows(IllegalStateException::class.java) {
                retry.downloadWithConnection(root, availableBytes = 4) { throw AssertionError("Unexpected network") }
            }
            assertTrue(rejected.message.orEmpty().contains("another 1 B"))
            assertEquals("abc", retry.downloadWithConnection(root, availableBytes = 5) { Fixture(it) }.readText())
            assertThrows(Exception::class.java) { download("partial") }
            assertEquals("abc", download("ignored").readText())
        } finally {
            root.deleteRecursively()
        }
    }
}
