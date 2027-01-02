package ai.nxrt.playground

import ai.nxrt.HubInstaller
import ai.nxrt.Session
import ai.nxrt.Tensor
import ai.nxrt.HubArtifact
import ai.nxrt.HubFile
import ai.nxrt.HubStorageCandidate
import ai.nxrt.HubStorageEstimate
import ai.nxrt.HubSelection
import ai.nxrt.ModelSource
import ai.nxrt.ModelStore
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.withTimeout
import ai.nxrt.StagingPolicy
import ai.nxrt.LocalFileSource
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.file.Files
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Test

class DownloadTest {
    @Test fun localSource() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val stage = Files.createTempDirectory(context.cacheDir.toPath(), "source").toFile()
        try {
            val data = ByteArray(70000) { it.toByte() }
            val source: ModelSource = LocalFileSource("../bad.onnx") { data.inputStream() }
            val policy = StagingPolicy(data.size.toLong())
            for (small in listOf(StagingPolicy(69999), policy.copy(availableBytes = 65536))) {
                check(runCatching { source.stage(stage, small) }.exceptionOrNull() is IllegalArgumentException)
                check(stage.list()!!.isEmpty())
            }
            var cancel = false
            val failure = runCatching {
                source.stage(stage, policy, progress = { _, _ -> cancel = true }) {
                    if (cancel) throw java.util.concurrent.CancellationException()
                }
            }.exceptionOrNull()
            check(failure is java.util.concurrent.CancellationException && stage.list()!!.isEmpty())
            val empty = LocalFileSource("empty") { byteArrayOf().inputStream() }
            check(runCatching { empty.stage(stage, policy) }.exceptionOrNull() is IllegalArgumentException)
            val progress = mutableListOf<Long>()
            val file = source.stage(stage, policy, progress = { size, expected ->
                check(expected == null)
                progress.add(size)
            })
            check(stage.listFiles()!!.single() == file && file.readBytes().contentEquals(data))
            check(progress == listOf(65536L, 70000L))
            check(LocalFileSource(file).stage(stage, policy).readBytes().contentEquals(data))
        } finally {
            stage.deleteRecursively()
        }
    }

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
            val downloads = HubInstaller(directory)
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

    @Test fun sharedDownload() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = Files.createTempDirectory(context.cacheDir.toPath(), "shared").toFile()
        val release = java.util.concurrent.CountDownLatch(1)
        try {
            val pin = HubArtifact(
                """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"model.onnx","bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}""",
                3)
            val calls = java.util.concurrent.atomic.AtomicInteger()
            val source = object : ModelSource {
                override val filename = pin.filename
                override fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit,
                                   checkCancelled: () -> Unit): File {
                    calls.incrementAndGet()
                    progress(1, 3)
                    val deadline = System.nanoTime() + 10_000_000_000L
                    while (!release.await(10, java.util.concurrent.TimeUnit.MILLISECONDS)) {
                        checkCancelled()
                        check(System.nanoTime() < deadline) { "Timed out waiting for release" }
                    }
                    checkCancelled()
                    pin.file(directory).writeText("abc")
                    return pin.open(directory)
                }
            }
            ModelStore.setLimit(directory, 3)
            val active = CompletableDeferred<Unit>()
            val only = async {
                HubInstaller(directory) { source }.install(pin, emptyList()) { n, _ -> if (n == 1L) active.complete(Unit) }
            }
            withTimeout(5000) { active.await() }
            only.cancelAndJoin()
            withTimeout(5000) {
                while (ModelStore.budget(directory).charged != 0L) kotlinx.coroutines.delay(5)
            }
            check(HubInstaller(directory).list().single().files.single().descriptor == pin.descriptor)
            val started = CompletableDeferred<Unit>()
            val joined = CompletableDeferred<Unit>()
            // A different encoder can serialize the same pin differently after restart.
            val restored = HubArtifact(" " + pin.descriptor, 3)
            val first = async {
                HubInstaller(directory) { source }.install(restored, emptyList()) { n, _ -> if (n == 1L) started.complete(Unit) }
            }
            withTimeout(5000) { started.await() }
            val store = HubInstaller(directory) { source }
            val second = async {
                store.install(HubSelection(pin, maxBytes = 3)) { n, _ -> if (n == 1L) joined.complete(Unit) }
            }
            withTimeout(5000) { joined.await() }
            val denied = runCatching { store.install(pin, emptyList(), 2) { _, _ -> } }
            check(denied.exceptionOrNull() is IllegalArgumentException)
            val conflict = HubArtifact(pin.descriptor.replace("ba7816", "aa7816"), 3)
            val mismatch = runCatching { store.install(conflict, emptyList()) { _, _ -> } }
            check(mismatch.exceptionOrNull() is IllegalStateException)
            first.cancelAndJoin()
            release.countDown()
            val root = second.await()
            check(calls.get() == 2 && ModelStore.roots(directory).single() == root)
            val data = HubSelection.withInstalled(root, 3) { paths ->
                ModelStore.remove(root)
                paths.single().readText()
            }
            check(data == "abc" && !root.exists())
        } finally {
            release.countDown()
            directory.deleteRecursively()
        }
    }

    @Test fun localInstallation() = runBlocking {
        val cache = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
        val directory = Files.createTempDirectory(cache.toPath(), "single").toFile()
        try {
            val input = File(directory, "original.onnx").apply { writeText("abc") }
            val source = LocalFileSource(input.name) { input.inputStream() }
            val policy = StagingPolicy(3)
            for (name in listOf("other.ONNX", "new.nxrtpackage", "example.onnx.textproto")) {
                val root = ModelStore.installLocal(source, directory, name, policy)
                val file = ModelStore.localFile(root)
                check(file.name == name && file.readText() == "abc")
                val extra = File(root, "other.nxrtpackage").apply { writeText("d") }
                check(runCatching { ModelStore.localFile(root) }.isFailure)
                check(extra.delete() && file.delete())
                check(runCatching { ModelStore.localFile(root) }.isFailure)
                Files.createSymbolicLink(file.toPath(), input.toPath())
                check(runCatching { ModelStore.localFile(root) }.isFailure)
                ModelStore.remove(root)
            }
            check(runCatching { ModelStore.installLocal(source, directory, "../escape.onnx", policy) }
                .exceptionOrNull() is IllegalArgumentException)
            check(directory.listFiles()?.single() == input)
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test fun modelEntrypoints() {
        val digest = "b".repeat(64)
        val files = listOf(
            HubFile("assets/tokenizer.json", 1, digest),
            HubFile("nested/model.ONNX", 7, digest),
            HubFile("model.onnx.data", 2, digest),
            HubFile("pkg.NxRtPackage", 4, digest),
            HubFile("large.onnx", HubInstaller.graphCeiling + 1, digest),
            HubFile("other.nxrtpackage", 1, null)
        )
        val models = HubStorageCandidate.rankModels(files, HubInstaller.ceiling, 100, ModelStore.Budget(0, null))
        check(models.map { it.file.name } == listOf("pkg.NxRtPackage", "nested/model.ONNX", "other.nxrtpackage", "large.onnx"))
        check(models[2].restriction == HubStorageCandidate.Restriction.MissingDigest)
        check(models[3].restriction == HubStorageCandidate.Restriction.FormatLimit)
        check(localModelName("nested/model.ONNX") == "local.onnx")
        check(localModelName("pkg.NxRtPackage") == "local.nxrtpackage")
        for (invalid in listOf("config.json", "model.onnx.data", "weights.zip", "model.onnx/", ".onnx")) {
            check(runCatching { localModelName(invalid) }.exceptionOrNull() is IllegalArgumentException)
        }
    }

    @Test fun storageCandidates() {
        check(runCatching { HubStorageCandidate.rank(emptyList(), -1, null, null) }.isFailure)
        val digest = "b".repeat(64)
        val files = listOf(HubFile("large", 9, digest), HubFile("missing", 1, null),
            HubFile("small", 3, digest), HubFile("other", 3, digest), HubFile("huge", Long.MAX_VALUE, digest))
        val ranked = HubStorageCandidate.rank(files, 7, 6, ModelStore.Budget(5, 8))
        check(ranked.map { it.file.name } == listOf("small", "other", "large", "huge", "missing"))
        check(ranked[0].status == HubStorageCandidate.Status.EstimatedFit)
        check(ranked[2].status == HubStorageCandidate.Status.OverBudget)
        check(ranked[2].quotaShortfall == 6L && ranked[2].modelShortfall == 2L)
        check(ranked[3].peakPayloadBytes == null)
        check(ranked[4].restriction == HubStorageCandidate.Restriction.MissingDigest)
        val pin = HubArtifact(
            """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"large","bytes":9,"sha256":"$digest"}""",
            9)
        val report = pin.inspectInstall(6)
        val small = HubArtifact(
            """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"small",
                "bytes":3,"sha256":"${"c".repeat(64)}"}""", 3)
        val ordered = HubSelection(pin, listOf(small), 12)
        val reversed = HubSelection(small, listOf(pin), 12)
        val grouped = HubStorageEstimate(ordered, 10, 17, ModelStore.Budget(5, 8))
        check(grouped.bytes == 12L && grouped.peakPayloadBytes == 18L)
        check(grouped.diskShortfall == 1L && grouped.modelShortfall == 2L && grouped.quotaShortfall == 9L)
        check(grouped.explanation.contains("Needs 9 B more quota"))
        check(grouped.status == HubStorageCandidate.Status.OverBudget)
        val missing = HubStorageEstimate(reversed, 12, null, null)
        check(missing.peakPayloadBytes == 21L && missing.status == HubStorageCandidate.Status.Unknown)
        check(missing.diskShortfall == null && missing.quotaShortfall == null)
        val unlimited = ModelStore.Budget(0, null)
        check(HubStorageEstimate(ordered, 12, 18, unlimited).status == HubStorageCandidate.Status.EstimatedFit)
        check(HubStorageEstimate(pin, 10, 6, unlimited).diskShortfall == report.shortfallBytes)
        check(ranked[2].diskShortfall == report.shortfallBytes && ranked[2].peakPayloadBytes == report.peakPayloadBytes)
        val unknown = HubStorageCandidate.rank(files, 10, null, null)
        check(unknown.first().status == HubStorageCandidate.Status.Unknown && unknown.first().quotaShortfall == null)
        val changed = HubStorageCandidate.rank(files, 10, 18, ModelStore.Budget(0, null)) { 10 }
        check(changed[2].status == HubStorageCandidate.Status.EstimatedFit)
        check(changed.last().restriction == HubStorageCandidate.Restriction.FormatLimit)
    }

    @Test fun offlineHubWorkflow() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = Files.createTempDirectory(context.cacheDir.toPath(), "offline").toFile()
        try {
            val bytes = context.assets.open("chat.nxrtpackage").use { it.readBytes() }
            val digest = java.security.MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            val pin = HubArtifact(
                """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"chat.nxrtpackage",
                   "bytes":${bytes.size},"sha256":"$digest"}""", limit)
            val installer = HubInstaller(directory) { LocalFileSource("chat.nxrtpackage") { bytes.inputStream() } }
            installer.install(pin)
            val root = ModelStore.roots(directory).single()
            val selection = HubSelection(pin, maxBytes = limit)
            check(selection.findInstallation(directory) == root)
            for (other in listOf(pin.descriptor.replace(digest, "0".repeat(64)),
                pin.descriptor.replace("a".repeat(40), "b".repeat(40)))) {
                check(HubSelection(HubArtifact(other, limit), maxBytes = limit).findInstallation(directory) == null)
            }
            val ids = HubSelection.withInstalled(root, limit) { files ->
                val driver = "pkg.nxrt.text.generate@1"
                val path = files.single().absolutePath
                val disabled = ai.nxrt.Model.withInspected(path, limit, disabledDrivers = setOf(driver)) { it.workflowReport }
                check(disabled.generationChoices.isEmpty() && driver in disabled.summary)
                check(disabled.inputInterfaces.isNotEmpty())
                val report = ai.nxrt.Model.withInspected(path, limit) { it.workflowReport }
                check(report.generationChoices.map { it.name } == listOf("reply"))
                ai.nxrt.Model.withInspected(path, limit) { model ->
                    check(report.generationChoices == model.generationChoices)
                    val choice = report.generationChoices.single()
                    val program = model.prepareTensors(entry = choice.program)
                    ModelStore.remove(root)
                    val result = mutableListOf<Long>()
                    program.tokens("user hello assistant", choice.name, 3, 2).collect { result += it.token }
                    result
                }
            }
            check(ids == listOf(4L, 5L) && !root.exists())
        } finally {
            directory.deleteRecursively()
        }
    }

    @Test fun failedUpdatePreservesInstalledRevision() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = Files.createTempDirectory(context.cacheDir.toPath(), "revision").toFile()
        try {
            val bytes = context.assets.open("external.nxrtpackage").use { it.readBytes() }
            val sidecar = "{}".encodeToByteArray()
            fun pin(revision: String, name: String, payload: ByteArray): HubArtifact {
                val hash = java.security.MessageDigest.getInstance("SHA-256").digest(payload)
                    .joinToString("") { "%02x".format(it) }
                return HubArtifact(
                    """{"repository":"test/model","revision":"${revision.repeat(40)}","filename":"$name","bytes":${payload.size},"sha256":"$hash"}""",
                    limit)
            }
            val old = pin("a", "model.nxrtpackage", bytes)
            val next = pin("b", "model.nxrtpackage", bytes)
            val config = pin("b", "config.json", sidecar)
            fun store(interrupt: Boolean = false, corrupt: Boolean = false) = HubInstaller(directory) { artifact ->
                object : ModelSource by artifact {
                    override fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit,
                                       checkCancelled: () -> Unit): File {
                        val companion = artifact.filename == config.filename
                        if (companion && interrupt) throw java.io.IOException("Transfer interrupted")
                        artifact.file(directory).writeBytes(if (companion) sidecar else bytes)
                        if (companion && corrupt) next.file(directory).writeBytes(ByteArray(bytes.size))
                        return artifact.open(directory)
                    }
                }
            }
            val root = store().install(old, emptyList()) { _, _ -> }
            fun verifyOld() {
                check(ModelStore.roots(directory).single() == root)
                check(ModelStore.budget(directory).charged == old.bytes)
                val saved = HubSelection.restore(File(root, "hub.json").readText(), limit)
                check(saved.files.single().descriptor == old.descriptor)
                Session.open(saved.open(root).single().absolutePath).use { session ->
                    val input = Tensor.floats(longArrayOf(1), floatArrayOf(3f))
                    check(session.run(mapOf("X" to input), listOf("Y")).getValue("Y").toFloatArray().single() == 5f)
                }
            }
            suspend fun update(source: HubInstaller) = source.install(next, listOf(config)) { _, _ -> }
            ModelStore.setLimit(directory, old.bytes)
            check(runCatching { update(store()) }.exceptionOrNull()?.message?.contains("quota") == true)
            verifyOld()
            ModelStore.setLimit(directory, old.bytes + next.bytes + config.bytes)
            check(runCatching { update(store(interrupt = true)) }.exceptionOrNull() is java.io.IOException)
            verifyOld()
            check(runCatching { update(store(corrupt = true)) }.isFailure)
            verifyOld()
            val retry = store()
            val saved = retry.list().single().files
            val replacement = retry.install(saved.first(), saved.drop(1)) { _, _ -> }
            check(ModelStore.roots(directory).toSet() == setOf(root, replacement))
            val restored = HubSelection.restore(File(replacement, "hub.json").readText(), limit)
            check(restored.files.first().descriptor == next.descriptor && restored.open(replacement).size == 2)
            // Neither missing nor same-size corrupted companions may reach inference.
            val companion = config.file(replacement)
            for (payload in listOf("[]", null)) {
                if (payload != null) companion.writeText(payload) else check(companion.delete())
                val error = runCatching {
                    HubSelection.withInstalled(replacement, limit) { error("Opened an incomplete selection") }
                }.exceptionOrNull()
                val message = checkNotNull(error?.message)
                check("config.json" in message && "Reinstall" in message && replacement.name !in message) { message }
            }
            ModelStore.remove(replacement)
            verifyOld()
            check(retry.list().isEmpty())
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
            val source: ModelSource = model
            check(source.filename == "model.onnx")
            check(runCatching { source.stage(directory, StagingPolicy(2)) }.exceptionOrNull() is IllegalArgumentException)
            val tokenizer = pin("tokenizer.json", 2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a")
            check(runCatching { HubSelection(model, listOf(model), 10) }.isFailure)
            check(runCatching { HubSelection(model, listOf(tokenizer), 4) }.isFailure)
            for ((old, new) in listOf("test/model" to "test/other", "a".repeat(40) to "b".repeat(40))) {
                val other = HubArtifact(tokenizer.descriptor.replace(old, new), 10)
                check(runCatching { HubSelection(model, listOf(other), 10) }.isFailure)
            }
            launch {
                cancel()
                HubInstaller(directory).install(model, listOf(tokenizer)) { _, _ -> }
                error("Cancelled install was published")
            }.join()
            val store = HubInstaller(directory)
            val item = store.list().single()
            check(item.files.map { it.url.toString() } == listOf(model, tokenizer).map { it.url.toString() })
            val conflict = runCatching { store.install(model, emptyList()) { _, _ -> } }.exceptionOrNull()
            check(conflict is IllegalStateException && conflict.message.orEmpty().contains("download plan"))
            model.file(item.root).writeText("abc")
            val cache = File(item.root, ".transfers")
            check(cache.mkdir())
            File(cache, "stale.part").writeText("partial")
            File(cache, tokenizer.file(cache).name + ".2.part").writeText("{}")
            val stray = File(item.root, "unverified")
            stray.writeText("x")
            val failure = runCatching { store.install(model, listOf(tokenizer)) }.exceptionOrNull()
            check(failure?.message.orEmpty().contains("Unexpected staging files"))
            check(stray.delete())
            val result = store.install(item.files.first(), item.files.drop(1)) { _, _ -> }
            check(model.open(result).readText() == "abc" && tokenizer.open(result).readText() == "{}")
            val manifest = File(result, "hub.json").readText()
            check(runCatching { HubSelection.restore(manifest + "[]", 5) }.isFailure)
            val restored = HubSelection.restore(manifest, 5)
            check(HubSelection(model, maxBytes = 5).findInstallation(directory) == null)
            check(HubSelection(tokenizer, listOf(model), 5).findInstallation(directory) == null)
            check(restored.identities == listOf(model.identity, tokenizer.identity))
            check(restored.open(result) == listOf(model.file(result), tokenizer.file(result)))
            check(runCatching { HubSelection.restore(manifest, 4) }.isFailure)
            tokenizer.file(result).writeText("[]")
            check(runCatching { restored.open(result) }.isFailure)
            check(tokenizer.file(result).delete())
            check(runCatching { restored.open(result) }.isFailure)
            check(!File(result, ".transfers").exists())
            check(store.list().isEmpty())
            check(item.root.mkdir())
            val broken = store.list().single()
            check(broken.files.isEmpty())
            val record = File(item.root, "download.json")
            record.writeText(HubSelection(model, maxBytes = 5).descriptor)
            for (stale in listOf(item, broken)) {
                check(runCatching { store.discard(stale) }.exceptionOrNull() is IllegalStateException)
                check(store.list().single().files.single().identity == model.identity)
            }
            check(record.delete())
            val nested = File(item.root, ".transfers").apply { mkdir() }
            Files.createSymbolicLink(File(nested, "installed").toPath(), result.toPath())
            store.discard(store.list().single())
            check(!item.root.exists() && model.open(result).readText() == "abc")
        } finally {
            directory.deleteRecursively()
        }
    }
}
