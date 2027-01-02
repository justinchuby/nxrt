package ai.nxrt.playground

import ai.nxrt.HubInstaller
import ai.nxrt.ModelStore
import ai.nxrt.PackagePreview
import ai.nxrt.Model.GenerationChoice
import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
import ai.nxrt.GenerationModel
import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.HubArtifact
import ai.nxrt.HubStorageCandidate
import ai.nxrt.HubStorageEstimate
import ai.nxrt.HubSelection
import ai.nxrt.LocalFileSource
import ai.nxrt.ModelFileFormat
import ai.nxrt.resolutionLimit
import ai.nxrt.selectModel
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
import androidx.compose.ui.graphics.asImageBitmap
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

private data class PackageCheck(val report: ai.nxrt.Model.WorkflowReport?, val details: String)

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
internal fun localModelName(filename: String): String {
    val format = requireNotNull(ModelFileFormat.fromFilename(filename)) {
        "Choose a .nxrtpackage or self-contained binary .onnx file."
    }
    return "local." + format.extension
}

private data class Entry(val root: File, val label: String = "", val identities: List<HubArtifact.Identity> = emptyList(), val assembled: Boolean = false, val packageBytes: Long? = null) {
    val packaged get() = packageBytes != null
    val source: String? get() = identities.firstOrNull()?.url
    fun storedPlan(): HubArtifact? = selection()?.files?.first()

    private fun selection(): HubSelection? = HubSelection.installed(root, HubInstaller.ceiling)

    fun open(): File = if (assembled) HubGroup.open(File(root, groupRecord).readText(), root, HubInstaller.ceiling)
        else selection()?.open(root)?.first() ?: ModelStore.localFile(root)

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
                val payload = plan?.file(root) ?: ModelStore.localFile(root)
                // Recover a crash between publishing the tree and committing its record.
                val saved = File(root, groupRecord)
                val pending = File(root, "pending.json")
                if (!saved.exists() && pending.isFile &&
                    runCatching { HubGroup.open(pending.readText(), root, HubInstaller.ceiling) }.isSuccess) {
                    Files.move(pending.toPath(), saved.toPath(), StandardCopyOption.ATOMIC_MOVE)
                }
                val bytes = plan?.bytes ?: payload.length()
                val size = if (selection != null && selection.files.size > 1)
                    "${selection.files.size} files · ${selection.bytes} bytes" else "$bytes bytes"
                Entry(root, "$name · $size · ${root.name.takeLast(6)}", selection?.identities.orEmpty(), saved.isFile,
                    bytes.takeIf { ModelFileFormat.fromFilename(payload.name) == ModelFileFormat.Package })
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
                LocalFileSource(requireNotNull(title) { "Missing filename. Select a named .nxrtpackage or .onnx file." }) {
                    context.contentResolver.openInputStream(selected)
                        ?: error("Cannot open the selected file. Check your read permission.")
                }
            }
            val name = bundled ?: localModelName(source.filename)
            val cap = minOf(budget, ModelFileFormat.fromFilename(name)?.resolutionLimit ?: HubInstaller.ceiling, HubInstaller.ceiling)
            ModelStore.installLocal(source, directory, name, StagingPolicy(cap, availableBytes())) { task.ensureActive() }
        } finally {
            transfer.value = null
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
    var catalog by remember(scene) { mutableStateOf<Examples?>(null) }
    LaunchedEffect(scene) { catalog = withContext(Dispatchers.IO) { context.examples(scene) } }
    val examples = catalog ?: return LinearProgressIndicator(Modifier.fillMaxWidth())
    val requested = scene?.let { examples[it] }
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

    fun changeModelLimit(size: Int) {
        if (modelLimit == size * 1048576L) return
        modelLimit = size * 1048576L
        weights = null
        declaration = null
        media = null
        packageCheck = null
        report = null
        result = null
        message = null
    }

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
        select(if (scene != null) items.find { it.identities == requested?.identities }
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
            val graph = if (scene != null) null else try {
                withContext(Dispatchers.IO) { Session.inspect(path.absolutePath, graphLimit) }
            } catch (error: Exception) {
                if (!slot.packaged || error is CancellationException) throw error
                details += "Default graph: ${error.message}"
                null
            }
            if (slot.packaged) {
                val report = try {
                    ai.nxrt.Model.withInspected(path.absolutePath, modelLimit, host) { it.workflowReport }
                } catch (error: Exception) {
                    if (error is CancellationException) throw error
                    details += "Workflow inspection failed. ${error.message}"
                    null
                }
                currentCoroutineContext().ensureActive()
                if (report != null) details += report.summary
                packageCheck = PackageCheck(report, details.joinToString("\n"))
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
        if (scene == null) PlaygroundHeading("Models")
        else if (entries == null) LinearProgressIndicator(Modifier.fillMaxWidth())
        else if (selectedEntry == null && requested != null) {
            Text(scene.subtitle, style = MaterialTheme.typography.titleLarge)
            Text("Download the model once from Hugging Face. Inputs stay on this device.",
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        val usingPackage = scene != null && selectedEntry?.packaged == true
        if (scene != null) {
            val packages = entries.orEmpty().filter { it.packaged }
            if (packages.isNotEmpty()) {
                var choosing by remember { mutableStateOf(false) }
                Box {
                    OutlinedButton({ choosing = true }, enabled = idle) { Text("Use installed package") }
                    DropdownMenu(expanded = choosing, onDismissRequest = { choosing = false }) {
                        packages.forEach { item ->
                            DropdownMenuItem(text = { Text(item.label) }, onClick = {
                                choosing = false
                                select(item)
                                if (checkNotNull(item.packageBytes) <= modelLimit) inspect(item, Inspection.Source)
                            })
                        }
                    }
                }
                if (usingPackage) {
                    val item = checkNotNull(selectedEntry)
                    val bytes = checkNotNull(item.packageBytes)
                    Text(item.label, style = MaterialTheme.typography.bodySmall)
                    TextButton({ select(entries?.find { it.identities == requested?.identities }) }, enabled = idle) {
                        Text("Use example")
                    }
                    // Archive size is a hint only. A workflow may use a subset of the package.
                    if (bytes > modelLimit) {
                        Text("Package size exceeds the current load limit. You can try the current limit. File size does not predict memory use.",
                            style = MaterialTheme.typography.bodySmall)
                        modelLimitsMiB.firstOrNull { bytes <= it * 1048576L }?.let { size ->
                            Button({
                                changeModelLimit(size)
                                inspect(item, Inspection.Source)
                            }, enabled = idle) { Text("Inspect with $size MiB limit") }
                        }
                    }
                    if (packageCheck == null && idle) {
                        OutlinedButton({ inspect(item, Inspection.Source) }) { Text("Inspect with ${modelLimit / 1048576} MiB limit") }
                    }
                }
            }
        }
        if (scene == null || usingPackage) {
            var limitMenu by remember { mutableStateOf(false) }
            Box {
                TextButton({ limitMenu = true }, enabled = idle) { Text("Model limit · ${modelLimit / 1048576} MiB") }
                DropdownMenu(expanded = limitMenu, onDismissRequest = { limitMenu = false }) {
                    for (size in modelLimitsMiB) {
                        DropdownMenuItem(text = { Text("$size MiB") }, onClick = {
                            limitMenu = false
                            changeModelLimit(size)
                        })
                    }
                }
            }
            if (modelLimit > limit) {
                Text("Applies to new installs and tensor graph loading. Binary graphs up to 2 GiB. Larger models may exhaust memory.",
                    style = MaterialTheme.typography.bodySmall)
            }
        }
        if (scene == null) {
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
        val unfinished = pending.filter {
            !usingPackage && (scene == null || (requested != null && it.selection?.identities == requested.identities))
        }
        if (!usingPackage && requested != null && (unfinished.isNotEmpty() || selectedEntry != null) && requested.bytes > modelLimit) {
            LimitPrompt(requested, modelLimit, idle) { changeModelLimit(requested.requiredMiB) }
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
        if (scene == null && items.isNotEmpty()) {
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
            val openStory: ((String) -> Unit)? = items.find { scene == null && it.identities == examples[Scene.Story]?.identities }?.let { destination ->
                { text ->
                    select(destination)
                    storyPrompt = text
                }
            }
            val openTicket: ((String) -> Unit)? = items.find { scene == null && it.identities == examples[Scene.Decision]?.identities }?.let { destination ->
                { text ->
                    select(destination)
                    ticket = text
                }
            }
            val demo = examples.demos.singleOrNull { it.identities == slot.identities }
            if (demo != null && !slot.packaged) key(slot.root) {
                val pin = demo.files.first()
                val run: (suspend () -> Unit) -> Unit = { useModel(slot, it) }
                when (demo.scene) {
                    Scene.Captions, null -> {
                        if (modelLimit < demo.bytes) Text("Choose 1024 MiB or higher to run captions.")
                        else {
                            val plan = if (demo.scene == Scene.Captions) CaptionPlan.nano(demo.selection, slot.root)
                                else CaptionPlan.starling(demo.selection, slot.root)
                            CaptionLab(plan, lifecycle, idle, run)
                        }
                    }
                    Scene.Voice -> {
                        if (modelLimit < demo.bytes) Text("Choose 256 MiB or higher under Model limit to load the installed voice.")
                        else {
                            val voice = remember(demo) { Synthesis(checkNotNull(demo.workflow)) }
                            ExampleVoiceLab(voice, slot.root, host, lifecycle, idle, run)
                        }
                    }
                    Scene.Decision -> DecisionLab(remember(demo) { Decision(checkNotNull(demo.workflow)) }, slot.root,
                        lifecycle, idle, ticket, { ticket = it }, run)
                    Scene.Story -> StoryLab(remember(demo) { Stories(checkNotNull(demo.workflow)) }, slot.root,
                        lifecycle, idle, storyPrompt, { storyPrompt = it }, run)
                    Scene.Transcribe -> SpeechLab(CTCSource.Catalog(pin, slot.root), lifecycle, idle, openStory, openTicket, run)
                    Scene.Art -> KolamLab(pin, slot.root, idle, run)
                    Scene.Segment -> SegmentLab(VisionSource.Catalog(pin, slot.root), lifecycle, idle, start = run)
                    Scene.Photo -> PhotoLab(VisionSource.Catalog(pin, slot.root), lifecycle, idle, openStory, run)
                    Scene.Digits -> Unit
                }
            }
            if (scene != null && !usingPackage) return@Column
            if (scene == null) {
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
            }
            packageCheck?.let { (report, details) ->
                val interfaces = report?.inputInterfaces.orEmpty()
                val workflows = interfaces.filter { scene?.presents(it) ?: true }
                val choices = if (scene == null || scene == Scene.Story) report?.generationChoices.orEmpty() else emptyList()
                if (scene != null && workflows.isEmpty() && choices.isEmpty()) {
                    if (report == null) Text(details, color = MaterialTheme.colorScheme.error)
                    else Text("No matching workflow for this scenario. Choose another package or use the example.")
                }
                var showDetails by remember(slot.root, details) { mutableStateOf(false) }
                TextButton({ showDetails = !showDetails }) {
                    Text(when {
                        choices.isNotEmpty() -> "Text workflow declared · execution untested"
                        scene != null || workflows.isNotEmpty() -> "Package details"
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
                                if (policy.sampleRate in 8000..192000 && policy.requiredSamples(interfaces)?.let { it <= minOf(960000, policy.sampleRate * 60) } == true) {
                                    CaptionLab(CaptionPlan.installed(slot::open, name, modelLimit, segmented = true), lifecycle, idle) {
                                        useModel(slot, it)
                                    }
                                } else Text("Live transcription requires a paired 8–192 kHz recognizer with windows up to 60 seconds and 960,000 samples.")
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
                                    CaptionLab(CaptionPlan.installed(slot::open, name, modelLimit, segmented = false), lifecycle, idle) {
                                        useModel(slot, it)
                                    }
                                } else Text("Playground needs 8–192 kHz audio and window and flush sizes up to 32000 samples.")
                            }
                        } else if (ctc != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("CTC transcription · ${item.entry ?: "Default"}")
                            }
                            if (expanded) {
                                if (ctc.sampleRate in 8000L..192000L && ctc.maxSamples >= (ctc.sampleRate + 9) / 10) {
                                    val source = CTCSource.Package(slot::open, item.entry, modelLimit,
                                        minOf(ctc.maxSamples, ctc.sampleRate * 10).toInt(), ctc.sampleRate.toInt())
                                    SpeechLab(source, lifecycle, idle, openStory, openTicket) { useModel(slot, it) }
                                } else Text("This entry declares ${ctc.sampleRate} Hz and ${ctc.maxSamples} samples. Playground needs 8–192 kHz and room for 0.1 seconds.")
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
                        } else if (item.videoCaption != null) {
                            VideoCaptionLab(slot.root, VisionSource.Package(slot::open, item.entry, modelLimit),
                                checkNotNull(item.videoCaption), lifecycle, idle)
                        } else if (task != null) {
                            var expanded by remember { mutableStateOf(false) }
                            OutlinedButton({ expanded = !expanded }, enabled = idle) {
                                Text("Photo workflow · ${item.entry ?: "Default"} · ${item.contract}")
                            }
                            val source = VisionSource.Package(slot::open, item.entry, modelLimit)
                            if (expanded) when (task) {
                                ai.nxrt.Model.ImageTask.PROMPTABLE_SEGMENTATION ->
                                    PromptLab(slot.root, source, checkNotNull(item.promptable), lifecycle, idle)
                                ai.nxrt.Model.ImageTask.CLASSIFICATION ->
                                    PhotoLab(source, lifecycle, idle, openStory) { useModel(slot, it) }
                                ai.nxrt.Model.ImageTask.FOREGROUND, ai.nxrt.Model.ImageTask.SEMANTIC_SEGMENTATION ->
                                    SegmentLab(source, lifecycle, idle, semantic = task == ai.nxrt.Model.ImageTask.SEMANTIC_SEGMENTATION) { useModel(slot, it) }
                            }
                        } else item.tensors?.let { ports ->
                            WorkflowEditor(slot, item, remember(item) { WorkflowForm(ports) }, modelLimit, idle, lifecycle) { useModel(slot, it) }
                        }
                    }
                }
                for (choice in choices) {
                    key(slot.root, choice) {
                        PackageGeneration(slot, choice, modelLimit, lifecycle, idle, { useModel(slot, it) }) { job?.cancel() }
                    }
                }
            }
            if (usingPackage) return@Column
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
        } else if (scene != null && requested == null) {
            Text("Example unavailable in this build. Use an installed package or add one in Models.")
        } else if (requested != null) {
            if (unfinished.isEmpty()) DemoCard(requested, modelLimit, idle,
                raiseLimit = { changeModelLimit(requested.requiredMiB) }) {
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
                        val format = requireNotNull(ModelFileFormat.fromFilename(file.filename)) { "Select a .nxrtpackage or binary .onnx file." }
                        plan = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            HubArtifact.resolve(file.repository, file.filename, format.resolutionLimit, file.revision) { task.ensureActive() }
                        }
                    }
                }, enabled = idle) { Text("Check Hub file") }
            } else {
                Text(selected.url.toString())
                Text(HubStorageEstimate(selected, modelLimit, diskBytes, budget).explanation)
                selected.notice?.let { PublisherNotice(it) }
                Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
                if (selected.notice?.restricted != true && ModelFileFormat.fromFilename(selected.filename) == ModelFileFormat.Package) {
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
            if (examples.unavailable.isNotEmpty()) {
                Text("Unavailable examples: " + examples.unavailable.joinToString() + ". Check the app installation.")
            }
            examples.demos.forEach { demo ->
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
        val matches = snapshot.files.filter { it.name.contains(filter, true) }
        HubStorageCandidate.rankModels(matches, modelLimit, diskBytes, budget)
    }
    Text("Fresh install estimates · smallest fitting files first. Extra assets and runtime memory unknown.",
        style = MaterialTheme.typography.bodySmall)
    if (files.isEmpty()) Text("No matching ONNX files or packages. Try a different filter or repository.")
    if (files.size > 20) Text("Showing 20 of ${files.size}. Narrow the filter to see more.")
    files.take(20).forEach { candidate ->
        val file = candidate.file
        TextButton({
            start { choose(withContext(Dispatchers.Default) { snapshot.selectModel(file.name) }) }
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
private fun PackageGeneration(slot: Entry, choice: GenerationChoice, limit: Long, lifecycle: Lifecycle, idle: Boolean, start: (suspend () -> Unit) -> Unit, stop: () -> Unit) {
    val host = LocalAdmission.current
    var chat by remember { mutableStateOf(choice.chat) }
    var history by remember { mutableStateOf(emptyList<ChatMessage>()) }
    var photo by remember { mutableStateOf<Pair<android.graphics.Bitmap, Tensor>?>(null) }
    val context = LocalContext.current.applicationContext
    var prompt by remember { mutableStateOf("") }
    var response by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("") }
    var running by remember { mutableStateOf(false) }
    var timing by remember { mutableStateOf<StreamTiming?>(null) }
    fun clearConversation() {
        photo = null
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
    val title = if (choice.rgb != null) "Photo chat" else "Text generation"
    Text("$title · ${choice.name}", style = MaterialTheme.typography.titleMedium)
    if (choice.rgb != null) {
        fun attach(uri: Uri?) = start {
            val selected = withContext(Dispatchers.IO) {
                val bitmap = context.photo(uri, null)
                bitmap to bitmap.input()
            }
            currentCoroutineContext().ensureActive()
            withContext(Dispatchers.Main.immediate) {
                if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                    val question = prompt
                    clearConversation()
                    prompt = question
                    photo = selected
                }
            }
        }
        val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
            if (uri != null) attach(uri)
        }
        photo?.let { androidx.compose.foundation.Image(it.first.asImageBitmap(), "Attached photo", Modifier.heightIn(max = 200.dp)) }
        OutlinedButton({ picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }, enabled = idle) {
            Text(if (photo == null) "Attach photo" else "Replace photo")
        }
        TextButton({ attach(null) }, enabled = idle) { Text("Use sample photo") }
        Text("Follow-up questions use this photo. Changing it starts a new conversation.")
    } else if (choice.chat) Row(
        Modifier.toggleable(value = chat, enabled = idle, role = Role.Checkbox) { value ->
            chat = value
            clearConversation()
        },
        verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
    ) {
        Checkbox(checked = chat, enabled = idle, onCheckedChange = null)
        Text("Use chat template")
    }
    Text(if (chat) "Each turn sends the full conversation. Switching modes, backgrounding or restarting clears this chat. The model stays installed."
        else "Enter a formatted prompt for this decoder.")
    if (history.isNotEmpty() || photo != null) {
        TextButton({ clearConversation() }, enabled = idle) { Text("Clear conversation") }
        history.forEachIndexed { index, message ->
            Text(if (message.role == ChatMessage.Role.USER) "You" else "Assistant",
                style = MaterialTheme.typography.labelMedium)
            Text(message.content, Modifier.testTag("turn-$index"))
            if (index == history.lastIndex && message.role == ChatMessage.Role.ASSISTANT) KeepText(message.content, idle)
        }
    }
    OutlinedTextField(prompt, { prompt = it; response = ""; status = ""; timing = null },
        modifier = Modifier.testTag("generation-input"), enabled = idle, label = { Text(if (chat) "Message" else "Raw prompt") })
    InsertText(if (chat) "message" else "raw prompt", prompt, idle) {
        prompt = it
        response = ""
        status = ""
        timing = null
    }
    var requested by remember { mutableStateOf(128) }
    val budget = choice.budget(requested)
    val outputLimit = budget.output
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
    choice.feedbackBytes(choice.maxRows)?.takeIf { it > 0 }?.let {
        Text("Feedback tensors at full context · $it bytes", style = MaterialTheme.typography.bodySmall)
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
                    val input = if (chat) GenerationModel.Input.Chat(
                        history + ChatMessage(ChatMessage.Role.USER, prompt), ChatOptions(65536, 1000000, image = photo?.let { ChatOptions.Image(0, it.second) })
                    ) else GenerationModel.Input.Text(prompt)
                    val stopped = ai.nxrt.Model.withInspected(file.absolutePath, limit, host) { owner ->
                        val program = owner.prepareGeneration(choice)
                        withContext(Dispatchers.Main.immediate) { status = "Generating…" }
                        val stream = program.generate(input, outputLimit, maxPromptTokens = 8192, outputBytes = 1 shl 20)
                        measured.consume(stream, started, host) { response = it }
                    }
                    status = if (stopped) "Finished · EOS" else "Finished · token limit"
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
        }, enabled = idle && prompt.isNotBlank() && (choice.rgb == null || photo != null)) { Text("Generate up to $outputLimit tokens") }
    }
    if (response.isNotEmpty()) {
        Text(response, Modifier.testTag("generation-output"))
        if (!running) KeepText(response, idle)
    }
    if (status.isNotEmpty()) Text(status, Modifier.testTag("generation-status"), style = MaterialTheme.typography.bodySmall)
    timing?.let { Text(it.summary(), style = MaterialTheme.typography.bodySmall) }
}

@Composable
private fun WorkflowEditor(slot: Entry, item: ai.nxrt.Model.Descriptor, form: WorkflowForm, limit: Long, idle: Boolean, lifecycle: Lifecycle,
                           start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    val edits = remember(form) { mutableStateMapOf<String, String>() }
    val sizes = remember(form) { mutableStateMapOf<WorkflowForm.Axis, String>() }
    val excluded = remember(form) { mutableStateMapOf<String, Boolean>() }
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
        if (form.ports.outputs.size > 1) {
            val selected = name !in excluded
            Row(
                Modifier.testTag("workflowOutput.$name").toggleable(selected, enabled = idle, role = Role.Checkbox) {
                    if (it) excluded.remove(name) else excluded[name] = true
                    result = ""
                },
                verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
            ) {
                Checkbox(checked = selected, enabled = idle, onCheckedChange = null)
                Text("Return " + form.label(name, port))
            }
        } else {
            Text("Output · " + form.label(name, port), style = MaterialTheme.typography.bodySmall)
        }
    }
    val names = form.ports.outputs.keys.filterNot { it in excluded }.sorted()
    val payload = try {
        editorPayload(form.payload(edits, sizes, media, names))
    } catch (error: IllegalArgumentException) {
        EditorPayload(error.message ?: "Check workflow input sizes.", true)
    }
    Text(payload.summary, Modifier.testTag("workflowPayload"), style = MaterialTheme.typography.bodySmall)
    if (names.isEmpty()) Text("Select at least one output.", style = MaterialTheme.typography.bodySmall)
    fun runWorkflow(measure: Boolean) {
        result = ""
        val values = edits.toMap()
        val dims = sizes.toMap()
        val attached = media
        start {
            result = withContext(Dispatchers.IO) {
                val inputs = form.feeds(values, dims, attached)
                val before = if (measure) ProcessMemory.read() else null
                val (text, memory) = ai.nxrt.Model.withInspected(slot.open().absolutePath, limit, host) { owner ->
                    val model = owner.prepareTensors(item.entry, item.contract, item.version)
                    val prepared = if (measure) ProcessMemory.read() else null
                    val outputs = model.run(inputs, names)
                    currentCoroutineContext().ensureActive()
                    val returned = if (measure) ProcessMemory.read() else null
                    val preview = names.joinToString("\n") { name ->
                        val value = outputs.getValue(name)
                        val preview = EditorType.from(value.dtype)?.preview(value.data) ?: "${value.data.size} bytes"
                        "$name ${value.shape.contentToString()} · $preview"
                    }
                    val inputBytes = inputs.values.sumOf { it.data.size.toLong() }
                    val outputBytes = outputs.values.sumOf { it.data.size.toLong() }
                    val text = "$preview\nActual tensors · inputs $inputBytes B · outputs $outputBytes B"
                    val memory = if (before != null && prepared != null && returned != null) {
                        RunMemory(before, prepared, listOf(returned))
                    } else null
                    text to memory
                }
                currentCoroutineContext().ensureActive()
                if (memory == null) text else text + "\n" + memory.workflowSummary(ProcessMemory.read())
            }
        }
    }
    val ready = idle && names.isNotEmpty() && !payload.blocked
    Button({ runWorkflow(false) }, enabled = ready) { Text("Run tensor workflow") }
    OutlinedButton({ runWorkflow(true) }, enabled = ready) { Text("Run with memory checks") }
    if (result.isNotEmpty()) Text(result, Modifier.testTag("workflowResult"))
}
