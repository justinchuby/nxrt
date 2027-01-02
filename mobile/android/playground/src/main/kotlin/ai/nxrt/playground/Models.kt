package ai.nxrt.playground

import ai.nxrt.HubInstaller
import ai.nxrt.ModelStore
import ai.nxrt.PackagePreview
import ai.nxrt.Model.GenerationChoice
import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
import ai.nxrt.TokenRendering
import ai.nxrt.GenerationEvent
import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.HubArtifact
import ai.nxrt.HubStorageCandidate
import ai.nxrt.HubStorageEstimate
import ai.nxrt.HubSelection
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelSource
import ai.nxrt.StagingPolicy
import ai.nxrt.HubGroup
import ai.nxrt.HubFileLink
import ai.nxrt.HubModel
import ai.nxrt.HubNotice
import ai.nxrt.HubSnapshot
import ai.nxrt.ModelDeclaration
import ai.nxrt.ModelPort
import ai.nxrt.Session
import ai.nxrt.SessionDiagnostics
import ai.nxrt.Tensor
import ai.nxrt.ValidationScope
import ai.nxrt.PreparationReport
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.SystemClock.elapsedRealtimeNanos
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.ui.semantics.Role
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONArray
import org.json.JSONObject

private data class PackageCheck(
    val available: Boolean, val details: String,
    val workflows: List<ai.nxrt.Model.Descriptor>, val choices: List<GenerationChoice>
)

private enum class Inspection { Source, Placement, Run, Measure, Extended, Compare, Activations }

private val devicePolicies = listOf(
    "Automatic" to PlacementPolicy.Automatic,
    "CPU only" to PlacementPolicy.Require(ExecutionDevice.CPU),
    "Prefer QNN" to PlacementPolicy.Prefer(ExecutionDevice.QNN),
    "Require QNN" to PlacementPolicy.Require(ExecutionDevice.QNN)
) + if (BuildConfig.BUNDLED_DRIFT_GLES) {
    listOf("Require Drift GLES" to PlacementPolicy.RequireDriftGles)
} else emptyList()

internal const val limit = 64L * 1024 * 1024

private const val groupRecord = "group.json"
private const val example = "relu.onnx.textproto"
private val mediaGraphs = mapOf(
    "mobilenet_input.onnx.textproto" to "Add RGB preprocessing",
    "nemo_features.onnx.textproto" to "Add speech features"
)

private const val generationExample = "chat.nxrtpackage"
private const val packagedExample = "external.nxrtpackage"
// Installation checks the current budget separately from metadata resolution.
private fun selectionLimit(name: String) = if (name.endsWith(".nxrtpackage", true)) Long.MAX_VALUE / 2 else HubInstaller.graphCeiling

private fun supported(name: String) = name.endsWith(".onnx", true) || name.endsWith(".nxrtpackage", true)
private fun localFile(root: File) = (mediaGraphs.keys + listOf(example, packagedExample, generationExample, "generation.nxrtpackage", "local.nxrtpackage"))
    .firstOrNull { File(root, it).isFile }?.let { File(root, it) } ?: File(root, "local.onnx")

private data class Entry(val root: File, val label: String = "", val identities: List<HubArtifact.Identity> = emptyList(), val assembled: Boolean = false, val packaged: Boolean = false) {
    val source: String? get() = identities.firstOrNull()?.url
    fun storedPlan(): HubArtifact? = selection()?.files?.first()

    private fun selection(): HubSelection? = HubSelection.installed(root, HubInstaller.ceiling)

    fun open(): File = if (assembled) HubGroup.open(File(root, groupRecord).readText(), root, HubInstaller.ceiling)
        else selection()?.open(root)?.first() ?: localFile(root)

    fun delete() {
        ModelStore.remove(root)
    }
}

/** Only committed directories appear in the library. ModelLab is the original single install. */
private class Library(private val context: Context) {
    private val directory = context.noBackupFilesDir
    val downloads = HubInstaller(directory)

    // Serialize descriptor reads and pending group recovery with deletion.
    fun entries(): List<Entry> = synchronized(ModelStore) {
        ModelStore.roots(directory).map { root ->
            runCatching {
                val selection = HubSelection.installed(root, HubInstaller.ceiling)
                val plan = selection?.files?.first()
                val name = if (plan != null) plan.url.path.substringAfterLast('/') else {
                    val title = File(root, "title")
                    if (title.isFile) title.readText() else "Local ONNX"
                }
                val payload = plan?.file(root) ?: localFile(root)
                // Recover a crash between publishing the tree and committing its record.
                val saved = File(root, groupRecord)
                val pending = File(root, "pending.json")
                if (!saved.exists() && pending.isFile &&
                    runCatching { HubGroup.open(pending.readText(), root, HubInstaller.ceiling) }.isSuccess) {
                    Files.move(pending.toPath(), saved.toPath(), StandardCopyOption.ATOMIC_MOVE)
                }
                val size = if (selection != null && selection.files.size > 1)
                    "${selection.files.size} files · ${selection.bytes} bytes" else "${payload.length()} bytes"
                Entry(root, "$name · $size · ${root.name.takeLast(6)}", selection?.identities.orEmpty(), saved.isFile,
                    payload.extension.equals("nxrtpackage", true))
            }.getOrDefault(Entry(root, "Unreadable model · ${root.name.takeLast(6)}"))
        }.sortedBy { it.label }
    }

    val transfer = MutableStateFlow<Pair<Long, Long>?>(null)

    fun availableBytes() = try { android.os.StatFs(directory.path).availableBytes }
        catch (_: IllegalArgumentException) { null }

    /** Completed blobs survive interruption. Publish the library marker last,
     * after the private assembly is complete and the selected graph is verified. */
    suspend fun complete(entry: Entry, group: HubGroup) = withContext(Dispatchers.IO) {
        val task = currentCoroutineContext()
        val root = entry.root
        val saved = File(root, groupRecord)
        check(!saved.exists()) { "Weights already installed. Reopen the library." }
        val pending = File(root, "pending.json")
        val restored = pending.isFile && pending.readText() == group.descriptor &&
            runCatching { HubGroup.open(group.descriptor, root, HubInstaller.ceiling) }.isSuccess
        if (!restored) {
            pending.writeText(group.descriptor)
            val missing = group.files.distinctBy { it.file(root) }.filter {
                task.ensureActive()
                !it.file(root).isFile || runCatching { it.open(root) }.isFailure
            }
            val total = missing.sumOf { it.bytes }
            val required = group.additionalPeakBytes - group.downloadBytes + total
            val available = availableBytes()
            check(available == null || available >= required) {
                "Free at least ${required - (available ?: 0)} more bytes to install weights."
            }
            ModelStore.reserving(root, total) {
                var completed = 0L
                try {
                    for (file in missing) {
                        task.ensureActive()
                        file.stage(root, StagingPolicy(file.bytes, availableBytes(), File(context.cacheDir, "HubTransfers")), progress = { received, _ ->
                            transfer.value = (completed + received) to total
                        }) { task.ensureActive() }
                        completed += file.bytes
                    }
                    task.ensureActive()
                    group.publish(root)
                } finally {
                    transfer.value = null
                }
            }
        }
        Files.move(pending.toPath(), saved.toPath(), StandardCopyOption.ATOMIC_MOVE)
    }

    suspend fun install(plan: HubArtifact?, uri: Uri?, bundled: String? = null, companions: List<HubArtifact> = emptyList(),
                        budget: Long = limit) = withContext(Dispatchers.IO) {
        if (bundled != null) check(entries().none { File(it.root, bundled).exists() }) {
            "This example is already installed. Select it from the library."
        }
        if (plan != null) {
            val pins = (listOf(plan) + companions).map { it.identity }
            check(entries().none { it.identities == pins }) {
                "This file selection is already installed. Select it from the library."
            }
            try {
                return@withContext downloads.install(plan, companions, budget) { done, total -> transfer.value = done to total }
            } finally {
                transfer.value = null
            }
        }
        val stage = Files.createTempDirectory(context.noBackupFilesDir.toPath(), "selection").toFile()
        try {
            val task = currentCoroutineContext()
            val source: ModelSource = if (bundled != null) {
                LocalFileSource(bundled) { context.assets.open(bundled) }
            } else {
                val selected = requireNotNull(uri)
                val title = runCatching {
                    val columns = arrayOf(android.provider.OpenableColumns.DISPLAY_NAME)
                    context.contentResolver.query(selected, columns, null, null, null)?.use { cursor ->
                        if (cursor.moveToFirst()) cursor.getString(0) else null
                    }
                }.getOrNull()
                LocalFileSource(title ?: "Local ONNX") {
                    context.contentResolver.openInputStream(selected)
                        ?: error("Cannot open the selected file. Check your read permission.")
                }
            }
            val name = bundled ?: if (source.filename.endsWith(".nxrtpackage", true)) "local.nxrtpackage" else "local.onnx"
            val cap = minOf(budget, selectionLimit(name), HubInstaller.ceiling)
            val file = source.stage(stage, StagingPolicy(cap, availableBytes())) { task.ensureActive() }
            Files.move(file.toPath(), File(stage, name).toPath())
            File(stage, "title").writeText(source.filename.take(128))
            task.ensureActive()
            ModelStore.publish(stage) { task.ensureActive() }
        } finally {
            transfer.value = null
            stage.deleteRecursively()
        }
    }
}

private fun label(port: ModelPort): String {
    val type = EditorType.from(port.dtype)?.name ?: "ONNX type ${port.dtype}"
    val shape = port.shape?.joinToString(" × ") { if (it < 0) "s${-it}" else it.toString() }
        ?.ifEmpty { "scalar" } ?: "unknown rank"
    return "${port.name} · $type · $shape"
}

private fun preview(outputs: Map<String, Tensor>): String = outputs.entries.joinToString("\n") { (name, tensor) ->
    val info = "$name · ${tensor.shape.contentToString()} · ${tensor.data.size} bytes"
    EditorType.from(tensor.dtype)?.let { info + "\n" + it.preview(tensor.data) } ?: info
}

private fun conditions(context: Context, host: ai.nxrt.ConcurrencyLimiter): HostConditions {
    val power = context.getSystemService(android.os.PowerManager::class.java)
    val thermal = if (Build.VERSION.SDK_INT < 29) "unavailable" else when (power.currentThermalStatus) {
        android.os.PowerManager.THERMAL_STATUS_NONE -> "none"
        android.os.PowerManager.THERMAL_STATUS_LIGHT -> "light"
        android.os.PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
        android.os.PowerManager.THERMAL_STATUS_SEVERE -> "severe"
        android.os.PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
        android.os.PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
        android.os.PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
        else -> "unavailable"
    }
    return HostConditions(host.snapshot().limit, power.isPowerSaveMode, thermal)
}

// A real device cannot be established from Build properties.
internal fun environmentHint(hardware: String, product: String): String =
    if (hardware in setOf("goldfish", "ranchu", "cutf_cvm") ||
        product.startsWith("sdk_gphone") || product.startsWith("aosp_cf_")) "emulator" else "unknown"

// Keep local history outside the export schema. Hash installed binaries on the worker
// only after an eligible comparison, including native libraries delivered in splits.
private object ValidationHistory {
    private var build: String? = null

    @Synchronized
    fun compare(context: Context, replay: Replay, report: PreparationReport, stats: SessionDiagnostics,
                before: HostConditions, agrees: Boolean): String {
        if (stats.device != "cpu" || listOf(Build.HARDWARE, Build.MODEL, Build.FINGERPRINT).any {
                it.isBlank() || it == Build.UNKNOWN
            }) return ""
        return try {
            val app = context.applicationInfo
            val id = build ?: (listOf(app.sourceDir) + app.splitSourceDirs.orEmpty()).joinToString(".") { path ->
                val digest = java.security.MessageDigest.getInstance("SHA-256")
                File(path).inputStream().use { stream ->
                    val buffer = ByteArray(1 shl 20)
                    while (true) {
                        val count = stream.read(buffer)
                        if (count < 0) break
                        digest.update(buffer, 0, count)
                    }
                }
                android.util.Base64.encodeToString(digest.digest(), android.util.Base64.NO_WRAP)
            }.also { build = it }
            val scope = ValidationScope.create(report, artifact = replay.recipe, adapter = "none", workflow = "graph",
                workload = replay.recipe, precision = "as-authored/f32-input", runtimeBuild = id,
                hardware = "${Build.HARDWARE}/${Build.MODEL}", osBuild = Build.FINGERPRINT, driver = "cpu/built-in",
                providerOptions = "default", budget = "${replay.maxLoadBytes}/${before.summary()}", check = "cpu-final-5/v1")
                ?: return ""
            val outcome = if (agrees) ValidationScope.Outcome.Agreed else ValidationScope.Outcome.Differed
            val record = scope.record(outcome, stats) ?: return ""
            val file = android.util.AtomicFile(File(context.cacheDir, "nxrt-last-comparison"))
            val previous = try { scope.previous(file.readFully()) } catch (_: java.io.IOException) { null }
            val stream = file.startWrite()
            try {
                stream.write(record)
                file.finishWrite(stream)
            } catch (error: java.io.IOException) {
                file.failWrite(stream)
                throw error
            }
            when (previous) {
                ValidationScope.Outcome.Agreed -> "\nPrevious comparison · final outputs agreed"
                ValidationScope.Outcome.Differed -> "\nPrevious comparison · final outputs differed"
                null -> "\nNo matching previous comparison"
            }
        } catch (_: java.io.IOException) { "" }
    }
}

// Identify only pinned public models. Never export a digest of user content.
private data class Replay(val recipe: String, val maxLoadBytes: Long)

private fun Context.replayFor(file: File, limit: Long, inputs: Map<String, Tensor>, names: List<String>): Replay? {
    val (name, tensor) = inputs.entries.singleOrNull() ?: return null
    if (tensor.dtype != 1) return null
    return try {
        val fixtures = JSONArray(assets.open("replay_cases.json").bufferedReader().use { it.readText() })
        val fixture = (0 until fixtures.length()).map { fixtures.getJSONObject(it) }.firstOrNull {
            val shape = it.getJSONArray("shape")
            it.getString("input") == name && names == listOf(it.getString("output")) &&
                tensor.shape.contentEquals(LongArray(shape.length()) { i -> shape.getLong(i) })
        } ?: return null
        val size = fixture.getInt("bytes")
        val bytes = tensor.data
        if (file.length() != size.toLong() || bytes.size.toLong() != tensor.shape.fold(4L, Long::times) ||
            bytes.any { it != 0.toByte() }) return null
        val hash = java.security.MessageDigest.getInstance("SHA-256")
        java.io.DataInputStream(file.inputStream()).use {
            val buffer = ByteArray(minOf(size, 65536))
            var remaining = size
            while (remaining > 0) {
                val n = minOf(remaining, buffer.size)
                it.readFully(buffer, 0, n)
                hash.update(buffer, 0, n)
                remaining -= n
            }
            if (it.read() != -1) return null
        }
        val actual = hash.digest().joinToString("") { "%02x".format(it) }
        if (actual == fixture.getString("sha256")) Replay(fixture.getString("recipe"), limit) else null
    } catch (_: org.json.JSONException) {
        null
    } catch (_: java.io.IOException) {
        null
    }
}

private class Measurement(val requestedPlacement: String, val cpuReference: CpuReference?,
                          val session: SessionDiagnostics, val samples: List<Long>,
                          val before: HostConditions, val after: HostConditions, val memory: RunMemory,
                          recipe: Replay?) {
    private val conditionCheck = before.assessment(listOfNotNull(after, cpuReference?.before, cpuReference?.after))
    private val replay = recipe.takeUnless { conditionCheck == "grantChanged" }
    private val warm = WarmLatency(samples)
    private val environment = environmentHint(Build.HARDWARE, Build.PRODUCT)
    private val pageSizeBytes = android.system.Os.sysconf(android.system.OsConstants._SC_PAGESIZE)
        .takeIf { it > 0 }

    fun json() = JSONObject().apply {
        put("schema", "nxrt.mobile.run.v7")
        put("conditionCheck", conditionCheck)
        put("requestedPlacement", requestedPlacement)
        put("cpuReference", cpuReference?.json())
        replay?.let {
            put("replay", JSONObject().put("recipe", it.recipe).put("maxLoadBytes", it.maxLoadBytes))
        }
        put("platform", "Android")
        put("environment", environment)
        put("pageSizeBytes", pageSizeBytes)
        put("memory", memory.json())
        put("before", before.json())
        put("after", after.json())
        put("osVersion", Build.VERSION.RELEASE)
        put("runtime", Session.runtimeVersion)
        put("samplesNanoseconds", JSONArray(samples))
        put("warm", warm.json())
        put("session", JSONObject().apply {
            put("device", session.device)
            put("mixedPlacement", session.mixedPlacement)
            put("fallback", session.fallback)
            put("loadNanoseconds", session.loadNanoseconds)
            put("successfulRuns", session.successfulRuns)
            put("totalRunNanoseconds", session.totalRunNanoseconds)
            put("lastRunNanoseconds", session.lastRunNanoseconds)
            put("cacheHits", session.cacheHits)
            put("cacheMisses", session.cacheMisses)
            put("prebindHits", session.prebindHits)
            put("plannedActivationBytes", session.plannedActivationBytes)
        })
    }.toString()

    fun summary(): String {
        fun ms(ns: Number) = "%.3f".format(ns.toDouble() / 1e6)
        val tail = warm.p95Nanoseconds?.let { " · p95 ${ms(it)}" }.orEmpty()
        val device = if (session.mixedPlacement) "mixed" else session.device
        val route = device + if (session.fallback) " · fallback" else ""
        val activation = session.plannedActivationBytes?.let { "Activation plan · $it bytes" }
            ?: "Use Estimate activations for a separate run."
        val check = when (conditionCheck) {
            "matched" -> "Host samples match"
            "incomplete" -> "Thermal data unavailable. Timing conditions are uncertain."
            "grantChanged" -> "Call limit changed. Repeat with a stable grant before comparing timings."
            else -> "Power or thermal state changed. Repeat before comparing timings."
        }
        val cpu = cpuReference?.let { "\nCPU before · ${it.before.summary()}\nCPU after · ${it.after.summary()}" }.orEmpty()
        return """
            $route · ${session.successfulRuns} runs
            Environment $environment${pageSizeBytes?.let { " · $it B pages" }.orEmpty()}
            Load ${ms(session.loadNanoseconds)} ms
            First ${ms(samples.first())} ms
            Warm ${warm.count} (ms) · median ${ms(warm.medianNanoseconds)} · SD ${ms(warm.populationStdDevNanoseconds)}$tail
            Kernel hits ${session.cacheHits} · misses ${session.cacheMisses} · prebound ${session.prebindHits}
            $activation
            Before · ${before.summary()}
            After · ${after.summary()}
        """.trimIndent() + cpu + "\n" + check + "\n" + memory.summary() +
            replay?.let { "\nReplay · ${it.recipe}" }.orEmpty() + cpuReference?.let { "\n" + it.summary() }.orEmpty()
    }
}

private val modelLimitsMiB = listOf(64, 256, 1024, 4096)

private class Demo(
    val scene: Scene?,
    val name: String,
    val description: String,
    val files: List<HubArtifact>,
    val linkLabel: String? = null,
    val link: String? = null
) {
    val identities = files.map { it.identity }
    val bytes = files.sumOf { it.bytes }
    val requiredMiB = modelLimitsMiB.first { bytes <= it * 1048576L }
}

@Composable
private fun DemoCard(
    demo: Demo, modelLimit: Long, idle: Boolean, installed: Boolean = false,
    raiseLimit: (() -> Unit)? = null, onClick: () -> Unit
) {
    val links = androidx.compose.ui.platform.LocalUriHandler.current
    val size = android.text.format.Formatter.formatShortFileSize(LocalContext.current, demo.bytes)
    val fits = modelLimit >= demo.bytes
    Surface(shape = androidx.compose.foundation.shape.RoundedCornerShape(20.dp)) {
        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                TaskMark(demo.scene ?: Scene.Transcribe)
                Column(Modifier.weight(1f)) {
                    val title = if (raiseLimit != null) demo.name else demo.scene?.title ?: "Streaming with encoder cache"
                    Text(title, style = MaterialTheme.typography.titleMedium)
                    Text(size, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
                }
            }
            Text(demo.description, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (demo.link != null && demo.linkLabel != null) {
                TextButton({ links.openUri(demo.link) }) { Text(demo.linkLabel) }
            }
            if (!fits && !installed) {
                if (raiseLimit == null) Text("Choose ${demo.requiredMiB} MiB or higher under Model limit.")
                else LimitPrompt(demo, modelLimit, idle, raiseLimit)
            }
            Button(onClick, enabled = idle && (fits || installed), modifier = Modifier.fillMaxWidth()) {
                Text(if (installed) "Open ${demo.name}" else "Download ${demo.name}")
            }
        }
    }
}

@Composable
private fun LimitPrompt(demo: Demo, modelLimit: Long, idle: Boolean, raiseLimit: () -> Unit) {
    Text("This model exceeds the ${modelLimit / 1048576} MiB limit. Larger models may exhaust memory.",
        style = MaterialTheme.typography.bodyMedium)
    OutlinedButton(raiseLimit, Modifier.fillMaxWidth(), enabled = idle) {
        Text("Set model limit to ${demo.requiredMiB} MiB")
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun Models(lifecycle: Lifecycle, scene: Scene? = null) {
    val host = LocalAdmission.current
    val activity = LocalContext.current
    val context = activity.applicationContext
    val nano = remember {
        val descriptor = context.assets.open("cohere.json").bufferedReader().use { it.readText() }
        HubSelection.restore(descriptor, HubInstaller.ceiling)
    }
    val starling = remember {
        val descriptor = context.assets.open("starling.json").bufferedReader().use { it.readText() }
        HubSelection.restore(descriptor, HubInstaller.ceiling)
    }
    val voice = remember { Synthesis(context) }
    val decision = remember { Decision(context) }
    val stories = remember { Stories(context) }
    val speech = remember {
        HubArtifact(context.assets.open("nemo.json").bufferedReader().use { it.readText() }, 30_000_000)
    }
    val kolam = remember {
        HubArtifact(context.assets.open("kolam.json").bufferedReader().use { it.readText() }, 3_000_000)
    }
    val segment = remember {
        HubArtifact(context.assets.open("u2netp.json").bufferedReader().use { it.readText() }, 5_000_000)
    }
    val vision = remember {
        HubArtifact(context.assets.open("mobilenet.json").bufferedReader().use { it.readText() }, 16_000_000)
    }
    // Both entry points use the same pins, companion files, and installation path.
    val demos = remember {
        listOf(
            Demo(Scene.Captions, "Nano", "Cohere Transcribe 2 Nano · Q4 · 14 languages · Apache 2.0",
                nano.files, "Review Nano model", "https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX"),
            Demo(Scene.Art, "Kolam Kala", "ai-journey-india/kolam-kala-dcgan · MIT", listOf(kolam)),
            Demo(Scene.Voice, "MMS voice", "Xenova/mms-tts-eng · Base model CC BY-NC 4.0 · Noncommercial use only",
                listOf(voice.model, voice.vocab), "Review MMS voice license", "https://huggingface.co/facebook/mms-tts-eng"),
            Demo(Scene.Segment, "U²-Net", "nfa04/u2netp-onnx · Apache-2.0", listOf(segment)),
            Demo(Scene.Photo, "MobileNetV2", "onnxmodelzoo/mobilenetv2-12 · Apache-2.0", listOf(vision)),
            Demo(Scene.Story, "TinyStories", "onnx-community/TinyStories-1M-ONNX · License unspecified",
                listOf(stories.model, stories.tokenizer), "Review model card", "https://huggingface.co/onnx-community/TinyStories-1M-ONNX"),
            Demo(Scene.Decision, "MobileBERT", "Xenova/mobilebert-uncased-mnli · License unspecified",
                listOf(decision.model, decision.tokenizer), "Review MobileBERT model card", "https://huggingface.co/Xenova/mobilebert-uncased-mnli"),
            Demo(Scene.Transcribe, "NeMo", "branchkit/nemo-ctc-en-conformer-small-onnx · CC BY 4.0", listOf(speech)),
            Demo(null, "Starling", "PengChengStarling · 8 languages · License unspecified", starling.files,
                "Review Starling model and samples", "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10")
        )
    }
    val byScene = remember(demos) { demos.filter { it.scene != null }.associateBy { it.scene } }
    fun demoFor(task: Scene) = byScene.getValue(task)
    val requested = scene?.let(::demoFor)
    val library = remember { Library(context) }
    val scope = rememberCoroutineScope()
    var source by remember { mutableStateOf(Source.Link) }
    var link by remember { mutableStateOf("https://huggingface.co/onnxmodelzoo/mnist-12/blob/main/mnist-12.onnx") }
    var repo by remember { mutableStateOf("onnxmodelzoo/mnist-12") }
    var revision by remember { mutableStateOf("main") }
    var filename by remember { mutableStateOf("mnist-12.onnx") }
    var modelLimit by remember { mutableStateOf(limit) }
    val graphLimit = minOf(modelLimit, HubInstaller.graphCeiling)
    var policy by remember { mutableStateOf(devicePolicies.first()) }
    var budget by remember { mutableStateOf<ModelStore.Budget?>(null) }
    var diskBytes by remember { mutableStateOf<Long?>(null) }
    var budgetRequest by remember { mutableLongStateOf(0L) }
    suspend fun updateBudget() {
        val request = ++budgetRequest
        val (current, available) = withContext(Dispatchers.IO) {
            runCatching { ModelStore.budget(context.noBackupFilesDir) }.getOrNull() to library.availableBytes()
        }
        if (budgetRequest != request) return
        budget = current
        diskBytes = available
    }
    var plan by remember { mutableStateOf<HubArtifact?>(null) }
    var pending by remember { mutableStateOf<List<HubInstaller.Item>>(emptyList()) }
    var entries by remember { mutableStateOf<List<Entry>?>(null) }
    var media by remember { mutableStateOf<MediaFeed?>(null) }
    var selectedEntry by remember { mutableStateOf<Entry?>(null) }
    var ticket by remember { mutableStateOf(billingTicket) }
    var storyPrompt by remember { mutableStateOf("Once upon a time") }
    var job by remember { mutableStateOf<Job?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var weights by remember { mutableStateOf<HubGroup?>(null) }
    val dimensions = remember { mutableStateMapOf<Long, String>() }
    var packageCheck by remember { mutableStateOf<PackageCheck?>(null) }
    var declaration by remember { mutableStateOf<ModelDeclaration?>(null) }
    var result by remember { mutableStateOf<String?>(null) }
    var report by remember { mutableStateOf<Measurement?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_START && entries != null) scope.launch { updateBudget() }
            if (event == Lifecycle.Event.ON_STOP) {
                job?.cancel()
                ticket = billingTicket
                storyPrompt = ""
                if (media != null) {
                    media = null
                    result = null
                    report = null
                }
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val edits = remember { mutableStateMapOf<String, String>() }

    fun select(entry: Entry?) {
        selectedEntry = entry
        ticket = billingTicket
        storyPrompt = "Once upon a time"
        weights = null
        dimensions.clear()
        plan = null
        declaration = null
        packageCheck = null
        edits.clear()
        media = null
        message = null
        result = null
        report = null
    }

    suspend fun refresh(preferred: File? = null) {
        val items = withContext(Dispatchers.IO) { library.entries() }
        pending = withContext(Dispatchers.IO) { library.downloads.list() }
        entries = items
        select(if (requested != null) items.find { it.identities == requested.identities }
            else items.find { it.root == preferred } ?: items.firstOrNull())
    }

    LaunchedEffect(library) {
        try {
            refresh()
            updateBudget()
        } catch (e: CancellationException) { throw e }
        catch (e: Exception) { message = e.message }
    }

    fun start(action: suspend () -> Unit) {
        if (job != null) return
        message = null
        result = null
        report = null
        job = scope.launch(start = CoroutineStart.LAZY) {
            try {
                action()
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                message = error.message ?: error.javaClass.simpleName
            } finally {
                withContext(NonCancellable) {
                    try {
                        pending = withContext(Dispatchers.IO) { library.downloads.list() }
                    } catch (error: Exception) {
                        message = error.message
                    }
                    updateBudget()
                    job = null
                }
            }
        }
        job?.start()
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) start { refresh(library.install(null, uri, budget = modelLimit)) }
    }

    fun useModel(slot: Entry, action: suspend () -> Unit) = start {
        check(slot.root == selectedEntry?.root) { "Select a saved model." }
        withContext(Dispatchers.IO) {
            ModelStore.withLease(slot.root) { withContext(Dispatchers.Main.immediate) { action() } }
        }
    }

    fun inspect(slot: Entry, mode: Inspection) = useModel(slot) {
        val count = when (mode) {
            Inspection.Measure, Inspection.Compare -> 5
            Inspection.Extended -> 51
            else -> 1
        }
        val measure = count > 1
        if (mode == Inspection.Source) {
            val path = withContext(Dispatchers.IO) { slot.open() }
            val details = mutableListOf<String>()
            val graph = try {
                withContext(Dispatchers.IO) { Session.inspect(path.absolutePath, graphLimit) }
            } catch (error: Exception) {
                if (!slot.packaged || error is CancellationException) throw error
                details += "Default graph: ${error.message}"
                null
            }
            if (slot.packaged) {
                val choices = mutableListOf<GenerationChoice>()
                val capabilities = try {
                    ai.nxrt.Model.withInspected(path.absolutePath, modelLimit, host) { inspected ->
                        choices += inspected.generationChoices
                        for (item in inspected.descriptors) {
                            for ((name, view) in item.generation) {
                                view.reason?.let { details += "$name · $it" }
                            }
                            val status = item.reason ?: "Ready to prepare"
                            details += "${item.entry ?: "Default"} · ${item.contract} v${item.version} · $status"
                        }
                        inspected.descriptors.filter { it.tensors != null || it.imageTask != null || it.synthesis != null || it.entailment != null || it.seededNormal != null || it.ctc != null || it.transducer != null || it.speech != null || it.utterances != null }
                    }
                } catch (error: Exception) {
                    if (error is CancellationException) throw error
                    details += "Workflow inspection failed. ${error.message}"
                    null
                }
                val available = choices.isNotEmpty() || try {
                    ai.nxrt.Model.checkTextGeneration(path)
                    details += "The default text workflow passed declaration checks. Device support and weights are checked at load."
                    true
                } catch (error: Exception) {
                    if (error is CancellationException) throw error
                    details += error.message ?: "Text workflow check failed"
                    false
                }
                currentCoroutineContext().ensureActive()
                packageCheck = PackageCheck(available, details.joinToString("\n"), capabilities.orEmpty(), choices)
            }
            media = null
            declaration = graph
            return@useModel
        }
        val source = checkNotNull(declaration) { "Inspect the model before running it." }
        val (requested, placement) = policy
        val inputs = edits.toMap()
        val attachment = media
        val sizes = dimensions.toMap()
        val (text, stats) = withContext(Dispatchers.Default) {
            val path = slot.open().absolutePath
            ensureActive()
            val before = if (measure) conditions(context, host) else null
            val estimate = mode == Inspection.Activations
            val sampleLoad = measure || mode == Inspection.Placement || estimate
            val baseline = if (sampleLoad) ProcessMemory.read() else null
            Session.open(path, diagnostics = sampleLoad, maxLoadBytes = graphLimit, placement = placement, admission = host).use { session ->
                ensureActive()
                val loaded = if (sampleLoad) ProcessMemory.read() else null
                val memorySamples = if (measure || estimate) ArrayList<ProcessMemory>(count) else null
                val evidence = session.preparationReport()
                if (mode == Inspection.Placement) {
                    val rss = RunMemory(checkNotNull(baseline), checkNotNull(loaded), emptyList())
                    return@use Pair(evidence.summary + "\n" + rss.loadSummary(), null)
                }
                val planning = estimate && session.enableActivationMemoryPlan()
                val signature = source.usingDefaults(evidence.signature)
                val tensors = feeds(source.signature, signature, inputs, sizes, attachment)
                val names = signature.outputs.map { it.name }
                val samples = mutableListOf<Long>()
                var last: SessionDiagnostics? = null
                var text: String? = null
                var candidate: Map<String, Tensor>? = null
                repeat(count) { index ->
                    ensureActive()
                    val outputs = session.run(tensors, names)
                    ensureActive()
                    memorySamples?.add(ProcessMemory.read())
                    if (measure) {
                        val snapshot = session.diagnostics()
                        samples.add(checkNotNull(snapshot.lastRunNanoseconds))
                        last = snapshot
                    }
                    if (index == count - 1) {
                        val summary = if (estimate) {
                            val memory = RunMemory(checkNotNull(baseline), checkNotNull(loaded), checkNotNull(memorySamples))
                            "\n" + memory.activationSummary(session.diagnostics().plannedActivationBytes, planning)
                        } else ""
                        text = "${evidence.routeSummary}$summary\n${preview(outputs)}"
                        if (mode == Inspection.Compare) candidate = outputs
                    }
                }
                val measurement = last?.let {
                    val after = conditions(context, host)
                    val reference = candidate?.let { final ->
                        session.close()
                        CpuReference.measure(path, graphLimit, host, tensors, names, final, count,
                            { conditions(context, host) }) { ensureActive() }
                    }
                    val replay = if (reference != null && inputs.isEmpty() && sizes.isEmpty() && attachment == null &&
                        requested in listOf("Automatic", "CPU only")) context.replayFor(File(path), graphLimit, tensors, names)
                        else null
                    checkNotNull(before)
                    if (replay != null && reference != null &&
                        before.assessment(listOf(after, reference.before, reference.after)) == "matched") {
                        ensureActive()
                        text += ValidationHistory.compare(context, replay, evidence, it, before, reference.agrees)
                    }
                    Measurement(requested, reference, it, samples, before, after,
                        RunMemory(checkNotNull(baseline), checkNotNull(loaded), checkNotNull(memorySamples)),
                        replay)
                }
                Pair(text, measurement)
            }
        }
        result = text
        report = stats
    }

    val transfer by library.transfer.collectAsState()
    val idle = job == null
    val scroll = rememberScrollState()
    LaunchedEffect(plan?.descriptor, selectedEntry?.root) {
        if (plan != null || selectedEntry != null) scroll.scrollTo(0)
    }
    @Composable
    fun ModelContent() = Column(
        Modifier.verticalScroll(scroll).padding(vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (requested == null) PlaygroundHeading("Models")
        else if (entries == null) LinearProgressIndicator(Modifier.fillMaxWidth())
        else if (selectedEntry == null) {
            Text(checkNotNull(scene).subtitle, style = MaterialTheme.typography.titleLarge)
            Text("Download the model once from Hugging Face. Inputs stay on this device.",
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (requested == null) {
            var limitMenu by remember { mutableStateOf(false) }
            Box {
                TextButton({ limitMenu = true }, enabled = idle) { Text("Model limit · ${modelLimit / 1048576} MiB") }
                DropdownMenu(expanded = limitMenu, onDismissRequest = { limitMenu = false }) {
                    for (size in modelLimitsMiB) {
                        DropdownMenuItem(text = { Text("$size MiB") }, onClick = {
                            limitMenu = false
                            modelLimit = size * 1048576L
                            weights = null
                            declaration = null
                            media = null
                            packageCheck = null
                            report = null
                            result = null
                            message = null
                        })
                    }
                }
            }
            if (modelLimit > limit) {
                Text("Applies to new installs and tensor graph loading. Binary graphs up to 2 GiB. Larger models may exhaust memory.",
                    style = MaterialTheme.typography.bodySmall)
            }
            var quotaMenu by remember { mutableStateOf(false) }
            Box {
                val used = budget?.let { "%.2f MiB".format(it.charged / 1048576.0) } ?: "unknown"
                val cap = budget?.let { current -> current.limit?.let { "${it / 1048576} MiB" } ?: "No limit" } ?: "unknown"
                TextButton({ quotaMenu = true }, enabled = idle && entries != null) {
                    Text("Library quota · $used / $cap")
                }
                DropdownMenu(expanded = quotaMenu, onDismissRequest = { quotaMenu = false }) {
                    for (size in listOf(null, 64, 128, 256, 512, 1024)) {
                        DropdownMenuItem(text = { Text(size?.let { "$it MiB" } ?: "No limit") }, onClick = {
                            quotaMenu = false
                            start {
                                withContext(Dispatchers.IO) {
                                    ModelStore.setLimit(context.noBackupFilesDir, size?.times(1048576L))
                                }
                            }
                        })
                    }
                }
            }
            Text("Use trusted ONNX models. Local imports must be self-contained. Check the license before downloading. File size does not predict runtime memory.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        message?.let { Text(it, Modifier.testTag("model-error"), color = MaterialTheme.colorScheme.error) }
        if (!idle && transfer == null) TextButton({ job?.cancel() }) { Text("Cancel") }
        val items = entries ?: return@Column
        val unfinished = pending.filter { requested == null || it.selection?.identities == requested.identities }
        if (requested != null && (unfinished.isNotEmpty() || selectedEntry != null) && requested.bytes > modelLimit) {
            LimitPrompt(requested, modelLimit, idle) { modelLimit = requested.requiredMiB * 1048576L }
            if (selectedEntry != null) return@Column
        }
        if (unfinished.isNotEmpty()) Text("Unfinished downloads", style = MaterialTheme.typography.titleMedium)
        for (item in unfinished) {
            val pin = item.files.firstOrNull()
            val selection = item.selection
            if (pin != null && selection != null) {
                Text(pin.url.toString(), style = MaterialTheme.typography.bodySmall)
                val estimate = HubStorageEstimate(selection, modelLimit, diskBytes, budget)
                Text("${item.files.size} files · ${estimate.explanation}")
                Text("Resume rechecks cached bytes before transferring each file.", style = MaterialTheme.typography.bodySmall)
                Button({
                    start { refresh(library.install(pin, null, companions = item.files.drop(1), budget = modelLimit)) }
                }, enabled = idle && selection.bytes <= modelLimit) { Text("Resume download") }
            } else {
                Text("Unreadable download plan")
            }
            TextButton({
                start { withContext(Dispatchers.IO) { library.downloads.discard(item) } }
            }, enabled = idle) { Text("Discard download") }
        }
        val slot = selectedEntry
        if (requested == null && items.isNotEmpty()) {
            var expanded by remember { mutableStateOf(false) }
            Box {
                OutlinedButton({ expanded = true }, enabled = idle) { Text("Library (${items.size})") }
                DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                    items.forEach { item ->
                        DropdownMenuItem(text = { Text(item.label) }, onClick = { expanded = false; select(item) })
                    }
                }
            }
            if (slot != null) TextButton({ select(null) }, enabled = idle) { Text("Add model") }
        }
        if (slot != null) {
            listOf(nano, starling).firstOrNull { slot.identities == it.identities }?.let { captions ->
                if (modelLimit < captions.bytes) Text("Choose 1024 MiB or higher to run captions.")
                else key(slot.root) {
                    val plan = if (captions == nano) CaptionPlan.Nano(captions, slot.root)
                        else CaptionPlan.Starling(captions, slot.root)
                    CaptionLab(plan, lifecycle, idle) { useModel(slot, it) }
                }
            }
            if (slot.identities == demoFor(Scene.Voice).identities) {
                if (modelLimit < demoFor(Scene.Voice).bytes) {
                    Text("Choose 256 MiB or higher under Model limit to load the installed voice.")
                } else {
                    key(slot.root) { SynthesisLab(null, lifecycle, idle, { voice.render(slot.root, host, it) }) { useModel(slot, it) } }
                }
            }
            if (slot.identities == demoFor(Scene.Decision).identities) {
                key(slot.root) { DecisionLab(decision, slot.root, lifecycle, idle, ticket, { ticket = it }) { useModel(slot, it) } }
            }
            if (slot.identities == demoFor(Scene.Story).identities) {
                key(slot.root) {
                    StoryLab(stories, slot.root, lifecycle, idle, storyPrompt, { storyPrompt = it }) { useModel(slot, it) }
                }
            }
            val openStory: ((String) -> Unit)? = items.find { requested == null && it.identities == demoFor(Scene.Story).identities }?.let { destination ->
                { text ->
                    select(destination)
                    storyPrompt = text
                }
            }
            val openTicket: ((String) -> Unit)? = items.find { requested == null && it.identities == demoFor(Scene.Decision).identities }?.let { destination ->
                { text ->
                    select(destination)
                    ticket = text
                }
            }
            if (slot.identities == demoFor(Scene.Transcribe).identities) {
                key(slot.root) { SpeechLab(CTCSource.Catalog(speech, slot.root), lifecycle, idle, openStory, openTicket) { useModel(slot, it) } }
            }
            if (slot.identities == demoFor(Scene.Art).identities) {
                key(slot.root) { KolamLab(kolam, slot.root, idle) { useModel(slot, it) } }
            }
            if (slot.identities == demoFor(Scene.Segment).identities) {
                key(slot.root) { SegmentLab(VisionSource.Catalog(segment, slot.root), lifecycle, idle) { useModel(slot, it) } }
            }
            if (slot.identities == demoFor(Scene.Photo).identities) {
                key(slot.root) { PhotoLab(VisionSource.Catalog(vision, slot.root), lifecycle, idle, openStory, { useModel(slot, it) }) }
            }
            if (requested != null) return@Column
            Text(slot.label)
            slot.source?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            Button({ inspect(slot, Inspection.Source) }, enabled = idle) { Text("Inspect model") }
            TextButton({
                start {
                    withContext(Dispatchers.IO) { slot.delete() }
                    refresh()
                }
            }, enabled = idle) { Text("Delete from Models") }
            if (slot.assembled && declaration == null) Text("External weights installed")
            packageCheck?.let { (available, details, workflows, choices) ->
                var showDetails by remember(slot.root, details) { mutableStateOf(false) }
                TextButton({ showDetails = !showDetails }) {
                    Text(when {
                        available -> "Text workflow declared · execution untested"
                        workflows.isNotEmpty() -> "Package details"
                        else -> "Text workflow unavailable"
                    })
                }
                if (showDetails) Text(details, style = MaterialTheme.typography.bodySmall)
                workflows.forEach { item ->
                    key(slot.root, item.contract, item.entry) {
                        val task = item.imageTask
                        val synthesis = item.synthesis
                        val entailment = item.entailment
                        val sampler = item.seededNormal
                        val ctc = item.ctc
                        val profile = item.transducer
                        val name = item.entry
                        val speech = item.speech
                        val policy = item.utterances
                        if (policy != null && name != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Live transcription · $name")
                            }
                            if (expanded) {
                                if (policy.sampleRate == 16000 && policy.requiredSamples(workflows)?.let { it <= 960000 } == true) {
                                    CaptionLab(CaptionPlan.Segmented(slot::open, name, modelLimit), lifecycle, idle) {
                                        useModel(slot, it)
                                    }
                                } else Text("Live transcription requires a paired 16 kHz recognizer with both clip and recognition windows up to 60 seconds.")
                            }
                        } else if (speech != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Package transcription · ${name ?: "Default"}")
                            }
                            if (expanded) {
                                if (speech.supportedWindow()) {
                                    PackageSpeech(name, speech, lifecycle, slot::open, modelLimit, idle) { useModel(slot, it) }
                                } else {
                                    Text("Package needs ${speech.sampleRate} Hz and ${speech.windowSamples} samples per window. Use 8–192 kHz and windows up to 60 seconds or 960,000 samples, whichever is smaller.")
                                }
                            }
                        } else if (profile != null && name != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Streaming transducer · $name")
                            }
                            if (expanded) {
                                if (profile.supportsCaptions()) {
                                    CaptionLab(CaptionPlan.Installed(slot::open, name, modelLimit), lifecycle, idle) {
                                        useModel(slot, it)
                                    }
                                } else Text("Playground needs 16 kHz audio and window and flush sizes up to 32000 samples.")
                            }
                        } else if (ctc != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("CTC transcription · ${item.entry ?: "Default"}")
                            }
                            if (expanded) {
                                if (ctc.sampleRate == 16000L && ctc.maxSamples >= 1600) {
                                    val source = CTCSource.Package(slot::open, item.entry, modelLimit,
                                        minOf(ctc.maxSamples, 160000L).toInt())
                                    SpeechLab(source, lifecycle, idle, openStory, openTicket) { useModel(slot, it) }
                                } else Text("This entry declares ${ctc.sampleRate} Hz and ${ctc.maxSamples} samples. Playground needs 16 kHz and at least 1600 samples.")
                            }
                        } else if (sampler != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Seeded sampling · ${item.entry ?: "Default"}")
                            }
                            if (expanded) SamplingLab(sampler, idle, { seed ->
                                val file = withContext(Dispatchers.IO) { slot.open() }
                                ai.nxrt.Model.withInspected(file.absolutePath, modelLimit, host) { owner ->
                                    owner.prepareSeededNormal(item.entry).sample(seed)
                                }
                            }) { useModel(slot, it) }
                        } else if (entailment != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Text entailment · ${item.entry ?: "Default"}")
                            }
                            if (expanded) ClaimLab(entailment, slot::open, item.entry, modelLimit, lifecycle, idle) {
                                useModel(slot, it)
                            }
                        } else if (synthesis != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Speech synthesis · ${item.entry ?: "Default"}")
                            }
                            if (expanded) {
                                if (synthesis.sampleRate in 8000L..192000L) {
                                    SynthesisLab(synthesis, lifecycle, idle, { text ->
                                        synthesizePackage(text, slot::open, item.entry, modelLimit, host)
                                    }) { useModel(slot, it) }
                                } else Text("Playback requires a sample rate between 8 and 192 kHz.")
                            }
                        } else if (task != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Photo workflow · ${item.entry ?: "Default"} · ${item.contract}")
                            }
                            val source = VisionSource.Package(slot::open, item.entry, modelLimit)
                            if (expanded) when (task) {
                                ai.nxrt.Model.ImageTask.CLASSIFICATION ->
                                    PhotoLab(source, lifecycle, idle, openStory) { useModel(slot, it) }
                                ai.nxrt.Model.ImageTask.FOREGROUND ->
                                    SegmentLab(source, lifecycle, idle) { useModel(slot, it) }
                            }
                        } else item.tensors?.let { ports ->
                            WorkflowEditor(slot, item, remember(item) { WorkflowForm(ports) }, modelLimit, idle, lifecycle) { useModel(slot, it) }
                        }
                    }
                }
                if (available) {
                    for (choice in choices.ifEmpty { listOf(null) }) {
                        key(slot.root, choice) {
                            PackageGeneration(slot, choice, modelLimit, lifecycle, idle, { useModel(slot, it) }) { job?.cancel() }
                        }
                    }
                }
            }
            val external = declaration?.externalInitializerTensors ?: 0L
            declaration?.let {
                Text("Source IR ${it.irVersion} · opset ${it.defaultOpset.takeIf { v -> v > 0 } ?: "unknown"}")
                if (slot.packaged) {
                    Text("Package default graph · weights checked at load")
                } else if (slot.assembled) {
                    Text("External weights verified")
                } else if (slot.source != null) {
                    if (external > 0) Text("External weights required · $external tensors")
                    val group = weights
                    if (group == null) {
                        OutlinedButton({
                            useModel(slot) {
                                weights = withContext(Dispatchers.IO) {
                                    val task = currentCoroutineContext()
                                    HubGroup.plan(checkNotNull(slot.storedPlan()), slot.root, modelLimit) { task.ensureActive() }
                                }
                            }
                        }, enabled = idle) { Text("Check Hub weights") }
                    } else if (group.files.isEmpty()) {
                        Text("No external tensor files declared.")
                    } else {
                        Text("Files: ${group.files.size} · ${group.downloadBytes} bytes to download · reserve up to ${group.additionalPeakBytes} bytes")
                        group.files.take(8).forEach { file -> Text("${file.url.path.substringAfterLast('/')} · ${file.bytes} bytes") }
                        if (group.files.size > 8) Text("Plus ${group.files.size - 8} more files")
                        Button({
                            useModel(slot) {
                                library.complete(slot, group)
                                refresh(slot.root)
                            }
                        }, enabled = idle) { Text("Install weights") }
                    }
                } else if (external > 0) Text("Local file needs external weights. Import from Hugging Face or choose a self-contained model.")
                if (external == 0L && result == null) Text("Declarations only. Operator support and runtime memory remain unknown.")
            }
            declaration?.signature?.let { signature ->
                Text("Inputs · leave blank for zeros", style = MaterialTheme.typography.titleMedium)
                editorSymbols(signature).forEach { dim ->
                    OutlinedTextField(dimensions[dim] ?: "1", { dimensions[dim] = it; result = null; report = null },
                        label = { Text("Size s${-dim}") }, enabled = idle, singleLine = true)
                }
                signature.inputs.forEach { port ->
                    Text(label(port) + if (port.hasInitializer == true) " · initializer" else "")
                    if (port.hasInitializer == true) return@forEach
                    val attached = media
                    if (attached?.name == port.name) {
                        Text("Media attached · " + attached.tensor.shape.contentToString())
                        TextButton({ media = null; result = null; report = null }, enabled = idle) { Text("Remove media") }
                    } else {
                        OutlinedTextField(edits[port.name].orEmpty(), { edits[port.name] = it; result = null; report = null },
                            label = { Text("Comma-separated values") }, enabled = idle)
                        if (attached == null) MediaInput.forPort(port)?.let { format ->
                            key(slot.root, port.name) {
                                MediaPicker(format, idle, ::start) { tensor ->
                                    val feed = MediaFeed(port, tensor)
                                    dimensions.putAll(feed.sizes)
                                    media = feed
                                }
                            }
                        }
                    }
                }
                Text("Outputs", style = MaterialTheme.typography.titleMedium)
                signature.outputs.forEach { Text(label(it)) }
                var choosing by remember { mutableStateOf(false) }
                Box {
                    OutlinedButton({ choosing = true }, enabled = idle) { Text("Placement · ${policy.first}") }
                    DropdownMenu(expanded = choosing, onDismissRequest = { choosing = false }) {
                        devicePolicies.forEach { choice ->
                            DropdownMenuItem(text = { Text(choice.first) }, onClick = {
                                choosing = false
                                policy = choice
                                result = null
                                report = null
                                message = null
                            })
                        }
                    }
                }
                if (policy.second.device == ExecutionDevice.QNN) {
                    Text("This build has no QNN provider. Prefer allows CPU fallback. Require rejects the run.")
                }
                val payload = editorPayload(signature, dimensions)
                Text(payload.summary, style = MaterialTheme.typography.bodySmall)
                val canPrepare = idle && (slot.packaged || slot.assembled || (external == 0L && weights?.files.isNullOrEmpty()))
                OutlinedButton({ inspect(slot, Inspection.Placement) }, enabled = canPrepare) { Text("Check placement") }
                val ready = canPrepare && !payload.blocked
                Button({ inspect(slot, Inspection.Run) }, enabled = ready) { Text("Run locally") }
                OutlinedButton({ inspect(slot, Inspection.Measure) }, enabled = ready) { Text("Measure 5 runs") }
                OutlinedButton({ inspect(slot, Inspection.Extended) }, enabled = ready) { Text("Measure 51 runs") }
                OutlinedButton({ inspect(slot, Inspection.Compare) }, enabled = ready) { Text("Compare 5 runs with CPU") }
                OutlinedButton({ inspect(slot, Inspection.Activations) }, enabled = ready) {
                    Text("Estimate activations · 1 run")
                }
                result?.let { Text(it) }
                report?.let { stats ->
                    Text("Local measurements", style = MaterialTheme.typography.titleMedium)
                    Text(stats.summary())
                    Text(if (stats.cpuReference == null)
                        "One session, same inputs. Native times exclude transfer to the app. Only the final output is shown."
                    else "Selected session first, then CPU. Same inputs. Float32 tolerance 1e-5 + 1e-4 × |CPU|. Other outputs must match exactly. Random or stateful results may differ.")
                    TextButton({
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_TEXT, stats.json())
                        }
                        activity.startActivity(Intent.createChooser(intent, "Share diagnostics"))
                    }) { Text("Share diagnostics") }
                }
            }
        } else if (requested != null) {
            if (unfinished.isEmpty()) DemoCard(requested, modelLimit, idle,
                raiseLimit = { modelLimit = requested.requiredMiB * 1048576L }) {
                start { refresh(library.install(requested.files.first(), null, companions = requested.files.drop(1), budget = modelLimit)) }
            }
        } else {
            val selected = plan
            Text("Hugging Face", style = MaterialTheme.typography.titleMedium)
            if (selected == null) {
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Source.entries.forEach { item ->
                        FilterChip(source == item, { source = item }, { Text(item.title) }, enabled = idle)
                    }
                }
                if (source == Source.Search) {
                    HubSearch(idle, modelLimit, diskBytes, budget, ::start) { pin ->
                        plan = pin
                    }
                } else if (source == Source.Link) {
                    OutlinedTextField(link, { link = it }, label = { Text("Hugging Face file URL") },
                        enabled = idle, singleLine = true)
                } else {
                    OutlinedTextField(repo, { repo = it }, label = { Text("Repository") }, enabled = idle, singleLine = true)
                    OutlinedTextField(revision, { revision = it }, label = { Text("Revision") }, enabled = idle, singleLine = true)
                    OutlinedTextField(filename, { filename = it }, label = { Text("File path") }, enabled = idle, singleLine = true)
                }
                if (source != Source.Search) Button({
                    start {
                        val file = if (source == Source.Link) HubFileLink.parse(link) else HubFileLink(repo, revision, filename)
                        require(supported(file.filename)) { "Select a .nxrtpackage or binary .onnx file." }
                        plan = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            HubArtifact.resolve(file.repository, file.filename, selectionLimit(file.filename), file.revision) { task.ensureActive() }
                        }
                    }
                }, enabled = idle) { Text("Check Hub file") }
            } else {
                Text(selected.url.toString())
                Text(HubStorageEstimate(selected, modelLimit, diskBytes, budget).explanation)
                selected.notice?.let { PublisherNotice(it) }
                Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
                if (selected.notice?.restricted != true && selected.url.path.endsWith(".nxrtpackage", ignoreCase = true)) {
                    var preview by remember(selected.descriptor) { mutableStateOf<PackagePreview?>(null) }
                    OutlinedButton({
                        start {
                            preview = null
                            preview = withContext(Dispatchers.IO) {
                                val task = currentCoroutineContext()
                                val tail = selected.previewTail { task.ensureActive() }
                                PackagePreview.fromTail(tail, selected.bytes)
                            }
                        }
                    }, enabled = idle) { Text("Preview package · up to ${minOf(selected.bytes, 262144L)} bytes") }
                    preview?.let { info ->
                        val manifest = if (info.hasManifest) "listed" else "absent"
                        Text("Unverified directory · ${info.entries} files · ${info.declaredBytes} bytes unpacked\n" +
                            "Graph manifest: $manifest · Workflow documents: ${info.metadataDocuments}",
                            style = MaterialTheme.typography.bodySmall)
                    }
                }
                if (selected.notice?.restricted == true) {
                    Text("Only public files can be installed.")
                } else if (selected.bytes <= modelLimit) {
                    Button({ start { refresh(library.install(selected, null, budget = modelLimit)) } }, enabled = idle) { Text("Install model") }
                } else {
                    Text(if (selected.bytes <= HubInstaller.ceiling) "Raise the model limit to install this file."
                        else "Preview only. Installation supports up to 4 GiB.")
                }
                TextButton({ plan = null }, enabled = idle) { Text("Change file") }
            }
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = idle) { Text("Choose local ONNX or package") }
            Text("Ready to try", style = MaterialTheme.typography.titleLarge)
            demos.forEach { demo ->
                val saved = items.find { it.identities == demo.identities }
                DemoCard(demo, modelLimit, idle, installed = saved != null) {
                    if (saved != null) select(saved)
                    else start { refresh(library.install(demo.files.first(), null, companions = demo.files.drop(1), budget = modelLimit)) }
                }
            }
            Text("Bundled examples", style = MaterialTheme.typography.titleLarge)
            OutlinedButton({ start { refresh(library.install(null, null, bundled = example)) } }, enabled = idle) {
                Text("Add bundled ReLU")
            }
            mediaGraphs.forEach { (graph, title) ->
                OutlinedButton({ start { refresh(library.install(null, null, bundled = graph)) } }, enabled = idle) {
                    Text(title)
                }
            }
            OutlinedButton({ start { refresh(library.install(null, null, bundled = generationExample)) } }, enabled = idle) {
                Text("Add text generation example")
            }
            OutlinedButton({ start { refresh(library.install(null, null, bundled = packagedExample)) } }, enabled = idle) {
                Text("Add bundled .nxrtpackage")
            }
        }
    }

    Column(
        Modifier.safeDrawingPadding().imePadding().padding(horizontal = 20.dp)
    ) {
        transfer?.let { (received, total) ->
            Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(if (received == total) "Verifying files…" else "Downloading · retry to resume")
                    LinearProgressIndicator(progress = { received.toFloat() / total }, modifier = Modifier.fillMaxWidth())
                }
                TextButton({ job?.cancel() }) { Text("Pause") }
            }
        }
        ModelContent()
    }
}

private enum class Source(val title: String) { Link("File link"), Repository("Repository"), Search("Search") }

private fun storageSummary(candidate: HubStorageCandidate): String {
    when (candidate.restriction) {
        HubStorageCandidate.Restriction.Empty -> return "Empty file"
        HubStorageCandidate.Restriction.MissingDigest -> return "Missing SHA-256"
        HubStorageCandidate.Restriction.FormatLimit -> return "Exceeds format limit"
        null -> Unit
    }
    val parts = mutableListOf("${candidate.file.bytes} bytes")
    if (candidate.status == HubStorageCandidate.Status.EstimatedFit) parts += "Estimated storage fit"
    if (candidate.modelShortfall > 0) parts += "Over model limit by ${candidate.modelShortfall} B"
    val quota = candidate.quotaShortfall
    if (quota == null) parts += "Quota unknown" else if (quota > 0) parts += "Needs $quota B more quota"
    val disk = candidate.diskShortfall
    if (disk == null) parts += "Free space unknown" else if (disk > 0) parts += "Free $disk B more for a fresh install"
    return parts.joinToString(" · ")
}

@Composable
private fun HubSearch(idle: Boolean, modelLimit: Long, diskBytes: Long?, budget: ModelStore.Budget?,
                      start: (suspend () -> Unit) -> Unit, choose: suspend (HubArtifact) -> Unit) {
    var query by remember { mutableStateOf("onnxmodelzoo/mnist-12") }
    var hits by remember { mutableStateOf<List<HubModel>?>(null) }
    var browser by remember { mutableStateOf<HubSnapshot?>(null) }
    var filter by remember { mutableStateOf("") }
    val snapshot = browser
    if (snapshot == null) {
        OutlinedTextField(query, { query = it; hits = null }, label = { Text("Model name or owner") },
            enabled = idle, singleLine = true)
        Button({
            start {
                hits = withContext(Dispatchers.IO) {
                    val task = currentCoroutineContext()
                    HubSnapshot.search(query) { task.ensureActive() }
                }
            }
        }, enabled = idle) { Text("Search Hugging Face") }
        hits?.let { results ->
            if (results.isEmpty()) Text("No repositories with a published revision found.")
            results.forEach { hit ->
                TextButton({
                    start {
                        browser = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            HubSnapshot.browse(hit.repository, hit.revision) { task.ensureActive() }
                        }
                        filter = ""
                    }
                }, modifier = Modifier.testTag("repo-${hit.repository}"), enabled = idle && !hit.restricted) {
                    Text(hit.repository + if (hit.restricted) " · Access restricted" else "")
                }
            }
        }
        return
    }
    Text(snapshot.repository, style = MaterialTheme.typography.titleMedium)
    Text("Revision ${snapshot.revision}", style = MaterialTheme.typography.bodySmall)
    PublisherNotice(snapshot.notice)
    TextButton({ browser = null }, enabled = idle) { Text("Back to results") }
    OutlinedTextField(filter, { filter = it }, label = { Text("Filter ONNX files and packages") }, enabled = idle, singleLine = true)
    val files = remember(snapshot, filter, modelLimit, diskBytes, budget) {
        val matches = snapshot.files.filter { supported(it.name) && it.name.contains(filter, true) }
        HubStorageCandidate.rank(matches, modelLimit, diskBytes, budget) { selectionLimit(it.name) }
    }
    Text("Fresh install estimates · smallest fitting files first. Extra assets and runtime memory unknown.",
        style = MaterialTheme.typography.bodySmall)
    if (files.isEmpty()) Text("No matching ONNX files or packages. Try a different filter or repository.")
    if (files.size > 20) Text("Showing 20 of ${files.size}. Narrow the filter to see more.")
    files.take(20).forEach { candidate ->
        val file = candidate.file
        TextButton({
            start { choose(withContext(Dispatchers.Default) { snapshot.select(file.name, selectionLimit(file.name)) }) }
        }, modifier = Modifier.testTag("file-${file.name}"), enabled = idle && candidate.restriction == null) {
            Column {
                Text(file.name)
                Text(storageSummary(candidate), style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun MediaPicker(format: MediaInput, idle: Boolean, start: (suspend () -> Unit) -> Unit,
                        picking: (Boolean) -> Unit = {}, attach: (Tensor) -> Unit) {
    val host = LocalAdmission.current
    val context = LocalContext.current.applicationContext
    var show by remember { mutableStateOf(false) }
    TextButton({ show = !show }, enabled = idle) { Text("Use media input") }
    if (!show) return
    Text(format.description)
    Text("Overrides typed values while attached and sets shared sizes. Check the model’s preprocessing requirements.")
    fun load(uri: Uri?) = start {
        val tensor = withContext(Dispatchers.IO) {
            when (format) {
                MediaInput.Waveform -> context.waveform(uri)
                is MediaInput.RGB -> context.photo(uri, format).input()
                MediaInput.ImageNet -> context.normalized(context.photo(uri), host)
            }
        }
        currentCoroutineContext().ensureActive()
        attach(tensor)
    }
    fun picked(uri: Uri?) {
        picking(false)
        uri?.let(::load)
    }
    if (format == MediaInput.Waveform) {
        val audio = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument(), ::picked)
        Button({ load(null) }, enabled = idle) { Text("Attach sample WAV") }
        OutlinedButton({
            audio.launch(arrayOf("audio/*"))
            picking(true)
        }, enabled = idle) { Text("Attach WAV") }
    } else {
        val photo = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia(), ::picked)
        Button({ load(null) }, enabled = idle) { Text("Attach sample photo") }
        OutlinedButton({
            photo.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            picking(true)
        }, enabled = idle) { Text("Attach photo") }
    }
}

@Composable
private fun PublisherNotice(notice: HubNotice) {
    val links = androidx.compose.ui.platform.LocalUriHandler.current
    var failed by remember(notice) { mutableStateOf(false) }
    Text("Declared license · " + notice.licenses.joinToString().ifEmpty { "Unavailable" })
    when (notice.restricted) {
        true -> Text("Access restricted")
        null -> Text("Access unknown")
        false -> Unit
    }
    TextButton({
        try {
            links.openUri(notice.cardUrl.toString())
        } catch (_: IllegalArgumentException) {
            failed = true
        }
    }) { Text("View model card") }
    if (failed) Text("No browser available. ${notice.cardUrl}")
}

@Composable
private fun PackageGeneration(slot: Entry, choice: GenerationChoice?, limit: Long, lifecycle: Lifecycle, idle: Boolean, start: (suspend () -> Unit) -> Unit, stop: () -> Unit) {
    val host = LocalAdmission.current
    var expanded by remember { mutableStateOf(choice != null) }
    var chat by remember { mutableStateOf(choice?.chat == true) }
    var history by remember { mutableStateOf(emptyList<ChatMessage>()) }
    var prompt by remember { mutableStateOf("") }
    var response by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("") }
    var running by remember { mutableStateOf(false) }
    var timing by remember { mutableStateOf<StreamTiming?>(null) }
    fun clearConversation() {
        history = emptyList()
        prompt = ""
        response = ""
        status = ""
        timing = null
    }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                clearConversation()
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    if (!expanded) {
        OutlinedButton({ expanded = true }, enabled = idle) { Text("Try text generation") }
        return
    }
    if (choice != null) Text("Text generation · ${choice.name}", style = MaterialTheme.typography.titleMedium)
    if (choice?.chat != false) Row(
        Modifier.toggleable(value = chat, enabled = idle, role = Role.Checkbox) { value ->
            chat = value
            clearConversation()
        },
        verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
    ) {
        Checkbox(checked = chat, enabled = idle, onCheckedChange = null)
        Text("Use chat template")
    }
    Text(if (chat) "Each turn sends the full conversation. Switching modes or leaving the foreground clears it."
        else "Enter a formatted prompt for this decoder.")
    if (history.isNotEmpty()) {
        TextButton({ clearConversation() }, enabled = idle) { Text("Clear conversation") }
        history.forEachIndexed { index, message ->
            Text(if (message.role == ChatMessage.Role.USER) "You" else "Assistant",
                style = MaterialTheme.typography.labelMedium)
            Text(message.content, Modifier.testTag("turn-$index"))
        }
    }
    OutlinedTextField(prompt, { prompt = it; response = ""; status = ""; timing = null },
        modifier = Modifier.testTag("generation-input"), enabled = idle, label = { Text(if (chat) "Message" else "Raw prompt") })
    var requested by remember { mutableStateOf(128) }
    val outputLimit = minOf(requested.toLong(), choice?.maxRows ?: 128L).toInt()
    if (choice != null) {
        var choosing by remember { mutableStateOf(false) }
        Box {
            TextButton({ choosing = true }, enabled = idle) { Text("Output limit · $outputLimit tokens") }
            DropdownMenu(expanded = choosing, onDismissRequest = { choosing = false }) {
                for (count in listOf(1, 2, 4, 8, 16, 32, 64, 128).filter { it <= choice.maxRows }) {
                    DropdownMenuItem(text = { Text(count.toString()) }, onClick = { requested = count; choosing = false })
                }
            }
        }
        Text("Prompt and output share ${choice.maxRows} rows. Reduce the limit for longer prompts.",
            style = MaterialTheme.typography.bodySmall)
    }
    if (running) {
        OutlinedButton(stop) { Text("Stop generation") }
    } else {
        Button({
            start {
                response = ""
                running = true
                timing = null
                val started = elapsedRealtimeNanos()
                val measured = StreamTiming()
                status = "Loading decoder…"
                try {
                    val file = withContext(Dispatchers.IO) { slot.open() }
                    check(host.snapshot().limit > 0) { "Generation paused. Return to the foreground and retry." }
                    if (choice != null) {
                        val messages = if (chat) history + ChatMessage(ChatMessage.Role.USER, prompt) else null
                        val input = prompt
                        val stopped = ai.nxrt.Model.withInspected(file.absolutePath, limit, host) { owner ->
                            val program = owner.prepareTensors(entry = choice.program)
                            withContext(Dispatchers.Main.immediate) { status = "Generating…" }
                            val stream = if (messages != null) program.chat(messages, choice.name,
                                ChatOptions(65536, 1000000), 8192, outputLimit, outputBytes = 1 shl 20)
                            else program.tokens(input, choice.name, 8192, outputLimit, outputBytes = 1 shl 20, rendering = TokenRendering.GENERATED)
                            measured.consume(stream, started, host) { response = it }
                        }
                        status = if (stopped) "Finished · EOS" else "Finished · token limit"
                    } else ai.nxrt.Model.withDecoder(file) { model ->
                        currentCoroutineContext().ensureActive()
                        status = "Generating…"
                        val stream = if (chat) model.chat(history + ChatMessage(ChatMessage.Role.USER, prompt), maxNewTokens = 128)
                            else model.generate(prompt, maxNewTokens = 128)
                        stream.collect { event ->
                            check(host.snapshot().limit > 0) { "Generation paused. Return to the foreground and retry." }
                            when (event) {
                                is GenerationEvent.Token -> {
                                    measured.record((elapsedRealtimeNanos() - started) / 1e9, event.text.isNotEmpty())
                                    response += event.text
                                }
                                is GenerationEvent.Finished -> status = "Finished · ${event.reason}"
                            }
                        }
                    }
                    currentCoroutineContext().ensureActive()
                    if (chat) {
                        history = history + listOf(ChatMessage(ChatMessage.Role.USER, prompt),
                            ChatMessage(ChatMessage.Role.ASSISTANT, response))
                        prompt = ""
                        response = ""
                    }
                    timing = measured
                } catch (error: CancellationException) {
                    status = "Stopped"
                    throw error
                } catch (error: Exception) {
                    status = error.message ?: "Could not generate. Check the package and prompt."
                } finally {
                    running = false
                }
            }
        }, enabled = idle && prompt.isNotBlank()) { Text("Generate up to $outputLimit tokens") }
    }
    if (response.isNotEmpty()) Text(response, Modifier.testTag("generation-output"))
    if (status.isNotEmpty()) Text(status, Modifier.testTag("generation-status"), style = MaterialTheme.typography.bodySmall)
    timing?.let { Text(it.summary(), style = MaterialTheme.typography.bodySmall) }
}

@Composable
private fun WorkflowEditor(slot: Entry, item: ai.nxrt.Model.Descriptor, form: WorkflowForm, limit: Long, idle: Boolean, lifecycle: Lifecycle,
                           start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    val edits = remember(form) { mutableStateMapOf<String, String>() }
    val sizes = remember(form) { mutableStateMapOf<WorkflowForm.Axis, String>() }
    var expanded by remember { mutableStateOf(false) }
    var result by remember(form) { mutableStateOf("") }
    var media by remember(form) { mutableStateOf<Map<String, Tensor>>(emptyMap()) }
    // A full-screen system picker stops the activity while adding a second attachment.
    var picking by remember(form) { mutableStateOf(false) }
    DisposableEffect(lifecycle, form) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_START) picking = false
            if (event == Lifecycle.Event.ON_STOP && !picking && media.isNotEmpty()) {
                media = emptyMap()
                result = ""
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    OutlinedButton({ expanded = !expanded }) {
        Text("Tensor workflow · ${item.entry ?: "Default"} · ${item.contract}")
    }
    if (!expanded) return
    Text("Enter comma-separated values. Blank required inputs use zeros. Blank optional inputs use package defaults.",
        style = MaterialTheme.typography.bodySmall)
    for (axis in form.axes) {
        OutlinedTextField(sizes[axis] ?: "1", { sizes[axis] = it; result = "" },
            label = { Text("Size ${axis.label}") }, enabled = idle)
    }
    for ((name, port) in form.ports.inputs.toSortedMap()) {
        Text(form.label(name, port))
        val attached = media[name]
        if (attached != null) {
            Text("Media attached · ${attached.shape.contentToString()}")
            TextButton({ media = media - name; result = "" }, enabled = idle) { Text("Remove media") }
        } else {
            OutlinedTextField(edits[name].orEmpty(), { edits[name] = it; result = "" },
                label = { Text("Values for $name") }, enabled = idle)
            MediaInput.forPort(port)?.let { format ->
                MediaPicker(format, idle, start, picking = { picking = it }) { tensor ->
                    val next = media + (name to tensor)
                    sizes.putAll(form.bindings(next))
                    media = next
                    result = ""
                }
            }
        }
    }
    for ((name, port) in form.ports.outputs.toSortedMap()) {
        Text("Output · " + form.label(name, port), style = MaterialTheme.typography.bodySmall)
    }
    Button({
        result = ""
        val values = edits.toMap()
        val dims = sizes.toMap()
        val attached = media
        start {
            result = withContext(Dispatchers.IO) {
                val inputs = form.feeds(values, dims, attached)
                val names = form.ports.outputs.keys.sorted()
                ai.nxrt.Model.withInspected(slot.open().absolutePath, limit, host) { owner ->
                    val model = owner.prepareTensors(item.entry, item.contract, item.version)
                    val outputs = model.run(inputs, names)
                    names.joinToString("\n") { name ->
                        val value = outputs.getValue(name)
                        val preview = EditorType.from(value.dtype)?.preview(value.data) ?: "${value.data.size} bytes"
                        "$name ${value.shape.contentToString()} · $preview"
                    }
                }
            }
        }
    }, enabled = idle && form.ports.outputs.isNotEmpty()) { Text("Run tensor workflow") }
    if (result.isNotEmpty()) Text(result, Modifier.testTag("workflowResult"))
}
