package ai.nxrt.playground

import ai.nxrt.GenerationModel
import ai.nxrt.GenerationEvent
import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.HubArtifact
import ai.nxrt.HubGroup
import ai.nxrt.HubFileLink
import ai.nxrt.HubModel
import ai.nxrt.HubSnapshot
import ai.nxrt.ModelDeclaration
import ai.nxrt.ModelPort
import ai.nxrt.ModelSignature
import ai.nxrt.Session
import ai.nxrt.SessionDiagnostics
import ai.nxrt.Tensor
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import java.io.File
import java.util.UUID
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONArray
import org.json.JSONObject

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

private const val generationExample = "generation.nxrtpackage"
private const val packagedExample = "external.nxrtpackage"
private fun supported(name: String) = name.endsWith(".onnx", true) || name.endsWith(".nxrtpackage", true)
private fun localFile(root: File) = listOf(example, packagedExample, generationExample, "local.nxrtpackage")
    .firstOrNull { File(root, it).isFile }?.let { File(root, it) } ?: File(root, "local.onnx")

private data class Entry(val root: File, val label: String = "", val source: String? = null, val assembled: Boolean = false, val packaged: Boolean = false) {
    fun storedPlan(): HubArtifact? {
        val pin = File(root, "hub.json")
        return if (pin.isFile) HubArtifact(pin.readText(), limit) else null
    }

    fun open(): File = if (assembled) HubGroup.open(File(root, groupRecord).readText(), root, limit)
        else storedPlan()?.open(root) ?: localFile(root)

    fun delete() {
        check(root.deleteRecursively()) { "Could not delete the local model. Check storage and retry." }
    }
}

/** Only committed directories appear in the library. ModelLab is the original single install. */
private class Library(private val context: Context) {
    private val directory = context.noBackupFilesDir
    val downloads = Downloads(directory)

    fun entries(): List<Entry> = checkNotNull(directory.listFiles()) { "Cannot read the model library." }
        .filter { root ->
            val suffix = root.name.removePrefix("ModelLab-")
            val known = root.name == "ModelLab" || (suffix != root.name &&
                runCatching { UUID.fromString(suffix).toString() == suffix }.getOrDefault(false))
            known && root.isDirectory && !Files.isSymbolicLink(root.toPath())
        }
        .map { root ->
            runCatching {
                val plan = Entry(root).storedPlan()
                val name = if (plan != null) plan.url.path.substringAfterLast('/') else {
                    val title = File(root, "title")
                    if (title.isFile) title.readText() else "Local ONNX"
                }
                val payload = plan?.file(root) ?: localFile(root)
                // Recover a crash between publishing the tree and committing its record.
                val saved = File(root, groupRecord)
                val pending = File(root, "pending.json")
                if (!saved.exists() && pending.isFile &&
                    runCatching { HubGroup.open(pending.readText(), root, limit) }.isSuccess) {
                    Files.move(pending.toPath(), saved.toPath(), StandardCopyOption.ATOMIC_MOVE)
                }
                Entry(root, "$name · ${payload.length()} bytes · ${root.name.takeLast(6)}", plan?.url?.toString(), saved.isFile,
                    payload.extension.equals("nxrtpackage", true))
            }.getOrDefault(Entry(root, "Unreadable model · ${root.name.takeLast(6)}"))
        }
        .sortedBy { it.label }

    val transfer = MutableStateFlow<Pair<Long, Long>?>(null)

    private fun availableBytes() = try { android.os.StatFs(directory.path).availableBytes }
        catch (_: IllegalArgumentException) { null }

    fun inspect(plan: HubArtifact) = plan.inspectInstall(availableBytes())

    /** Completed blobs survive interruption. Publish the library marker last,
     * after the private assembly is complete and the selected graph is verified. */
    suspend fun complete(entry: Entry, group: HubGroup) = withContext(Dispatchers.IO) {
        val task = currentCoroutineContext()
        val root = entry.root
        val saved = File(root, groupRecord)
        check(!saved.exists()) { "Weights already installed. Reopen the library." }
        val pending = File(root, "pending.json")
        val restored = pending.isFile && pending.readText() == group.descriptor &&
            runCatching { HubGroup.open(group.descriptor, root, limit) }.isSuccess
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
            var completed = 0L
            try {
                for (file in missing) {
                    task.ensureActive()
                    file.download(root, File(context.cacheDir, "HubTransfers"), progress = { received, _ ->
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
        Files.move(pending.toPath(), saved.toPath(), StandardCopyOption.ATOMIC_MOVE)
    }

    suspend fun install(plan: HubArtifact?, uri: Uri?, bundled: String? = null, companions: List<HubArtifact> = emptyList()) = withContext(Dispatchers.IO) {
        if (bundled != null) check(entries().none { File(it.root, bundled).exists() }) {
            "This example is already installed. Select it from the library."
        }
        if (plan != null) {
            check(entries().none { it.source == plan.url.toString() }) {
                "This revision is already installed. Select it from the library."
            }
            try {
                return@withContext downloads.install(plan, companions) { done, total -> transfer.value = done to total }
            } finally {
                transfer.value = null
            }
        }
        val root = File(directory, "ModelLab-${UUID.randomUUID()}")
        val stage = Files.createTempDirectory(context.noBackupFilesDir.toPath(), "selection").toFile()
        try {
            val task = currentCoroutineContext()
            if (bundled != null) {
                context.assets.open(bundled).use { input ->
                    File(stage, bundled).outputStream().use { output -> input.copyTo(output) }
                }
                File(stage, "title").writeText(bundled)
            } else {
                val source = requireNotNull(uri)
                val input = context.contentResolver.openInputStream(source)
                    ?: error("Cannot open the selected file. Check your read permission.")
                input.use {
                    val title = runCatching {
                        val columns = arrayOf(android.provider.OpenableColumns.DISPLAY_NAME)
                        context.contentResolver.query(source, columns, null, null, null)?.use { cursor ->
                            if (cursor.moveToFirst()) cursor.getString(0) else null
                        }
                    }.getOrNull()
                    File(stage, "title").writeText(title?.take(128) ?: "Local ONNX")
                    val file = if (title?.endsWith(".nxrtpackage", true) == true) "local.nxrtpackage" else "local.onnx"
                    File(stage, file).outputStream().use { output ->
                        val buffer = ByteArray(65536)
                        var total = 0L
                        while (true) {
                            task.ensureActive()
                            val n = input.read(buffer)
                            if (n < 0) break
                            total += n
                            require(total <= limit) { "Choose a model up to 64 MiB." }
                            output.write(buffer, 0, n)
                        }
                        require(total > 0) { "Empty file. Choose a .nxrtpackage or binary ONNX model." }
                    }
                }
            }
            task.ensureActive()
            Files.move(stage.toPath(), root.toPath(), StandardCopyOption.ATOMIC_MOVE)
            root
        } finally {
            transfer.value = null
            stage.deleteRecursively()
        }
    }
}

private fun label(port: ModelPort): String {
    val type = if (port.dtype == 1) "Float32" else "ONNX type ${port.dtype}"
    val shape = port.shape?.joinToString(" × ") { if (it < 0) "s${-it}" else it.toString() }
        ?.ifEmpty { "scalar" } ?: "unknown rank"
    return "${port.name} · $type · $shape"
}

internal fun feeds(signature: ModelSignature, edits: Map<String, String>, firstAxis: String = "1"): Map<String, Tensor> {
    var remaining = 1_000_000L
    return signature.inputs.associate { port ->
        val declared = port.shape
        require(port.dtype == 1 && declared != null && declared.drop(1).all { it >= 0 }) {
            "Use Float32 inputs with fixed dimensions after the first axis for ${port.name}."
        }
        val shape = declared.map { dim ->
            if (dim >= 0) dim else firstAxis.toLongOrNull()?.takeIf { it in 1..1_000_000L }
                ?: error("Enter a first axis size between 1 and 1000000.")
        }
        var count = 1L
        for (n in shape) {
            require(n == 0L || count <= remaining / n) { "The editor accepts one million elements total." }
            count *= n
        }
        require(count <= remaining) { "Too many input values. Choose a smaller graph." }
        remaining -= count
        val text = edits[port.name].orEmpty().trim()
        val values = if (text.isEmpty()) FloatArray(count.toInt()) else {
            val parts = text.split(',')
            require(parts.size.toLong() == count) { "Enter $count numbers for ${port.name}." }
            FloatArray(parts.size) { i ->
                parts[i].trim().toFloatOrNull()?.takeIf { it.isFinite() }
                    ?: error("Enter finite numbers separated by commas for ${port.name}.")
            }
        }
        port.name to Tensor.floats(shape.toLongArray(), values)
    }
}

private fun preview(outputs: Map<String, Tensor>): String = outputs.entries.joinToString("\n") { (name, tensor) ->
    val info = "$name · ${tensor.shape.contentToString()} · ${tensor.data.size} bytes"
    if (tensor.dtype != 1) info else {
        val buffer = ByteBuffer.wrap(tensor.data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        info + "\n" + List(minOf(buffer.remaining(), 8)) { buffer.get() }.joinToString()
    }
}

// Only this allowlisted payload can reach the system share sheet.
private class HostConditions(context: Context, host: ai.nxrt.HostAdmission) {
    private val callLimit = host.snapshot().limit
    private val lowPower: Boolean
    private val thermal: String

    init {
        val power = context.getSystemService(android.os.PowerManager::class.java)
        lowPower = power.isPowerSaveMode
        thermal = if (Build.VERSION.SDK_INT < 29) "unavailable" else when (power.currentThermalStatus) {
            android.os.PowerManager.THERMAL_STATUS_NONE -> "none"
            android.os.PowerManager.THERMAL_STATUS_LIGHT -> "light"
            android.os.PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
            android.os.PowerManager.THERMAL_STATUS_SEVERE -> "severe"
            android.os.PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
            android.os.PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
            android.os.PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
            else -> "unavailable"
        }
    }

    fun json() = JSONObject().put("callLimit", callLimit).put("lowPower", lowPower).put("thermal", thermal)
    fun summary() = "$thermal · low power ${if (lowPower) "on" else "off"} · call limit $callLimit"
}

private class Measurement(val session: SessionDiagnostics, val samples: List<Long>,
                          val before: HostConditions, val after: HostConditions) {
    fun json() = JSONObject().apply {
        put("schema", "nxrt.mobile.run.v2")
        put("platform", "Android")
        put("before", before.json())
        put("after", after.json())
        put("osVersion", Build.VERSION.RELEASE)
        put("runtime", Session.runtimeVersion)
        put("samplesNanoseconds", JSONArray(samples))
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
        fun ms(ns: Long) = "%.3f".format(ns / 1e6)
        val device = if (session.mixedPlacement) "mixed" else session.device
        val route = device + if (session.fallback) " · fallback" else ""
        val activation = session.plannedActivationBytes?.let { "$it bytes" } ?: "unavailable"
        return """
            $route · ${session.successfulRuns} runs
            Load ${ms(session.loadNanoseconds)} ms
            First ${ms(samples.first())} ms
            Next four (ms) ${samples.drop(1).joinToString { ms(it) }}
            Kernel hits ${session.cacheHits} · misses ${session.cacheMisses} · prebound ${session.prebindHits}
            Activation plan $activation
            Process peak unavailable
            Before · ${before.summary()}
            After · ${after.summary()}
        """.trimIndent()
    }
}

@Composable
internal fun Models(lifecycle: Lifecycle) {
    val host = LocalAdmission.current
    val activity = LocalContext.current
    val context = activity.applicationContext
    val stories = remember { Stories(context) }
    val speech = remember {
        HubArtifact(context.assets.open("nemo.json").bufferedReader().use { it.readText() }, 30_000_000)
    }
    val vision = remember {
        HubArtifact(context.assets.open("mobilenet.json").bufferedReader().use { it.readText() }, 16_000_000)
    }
    val library = remember { Library(context) }
    val scope = rememberCoroutineScope()
    var source by remember { mutableStateOf(Source.Link) }
    var link by remember { mutableStateOf("https://huggingface.co/onnxmodelzoo/mnist-12/blob/main/mnist-12.onnx") }
    var repo by remember { mutableStateOf("onnxmodelzoo/mnist-12") }
    var revision by remember { mutableStateOf("main") }
    var filename by remember { mutableStateOf("mnist-12.onnx") }
    var policy by remember { mutableStateOf(devicePolicies.first()) }
    var storage by remember { mutableStateOf("") }
    var plan by remember { mutableStateOf<HubArtifact?>(null) }
    var pending by remember { mutableStateOf<List<Downloads.Item>>(emptyList()) }
    var entries by remember { mutableStateOf<List<Entry>?>(null) }
    var selectedEntry by remember { mutableStateOf<Entry?>(null) }
    var job by remember { mutableStateOf<Job?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var weights by remember { mutableStateOf<HubGroup?>(null) }
    var firstAxis by remember { mutableStateOf("1") }
    var declaration by remember { mutableStateOf<ModelDeclaration?>(null) }
    var ports by remember { mutableStateOf<ModelSignature?>(null) }
    var result by remember { mutableStateOf<String?>(null) }
    var report by remember { mutableStateOf<Measurement?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) job?.cancel()
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val edits = remember { mutableStateMapOf<String, String>() }

    fun select(entry: Entry?) {
        selectedEntry = entry
        weights = null
        firstAxis = "1"
        plan = null
        declaration = null
        ports = null
        edits.clear()
        message = null
        result = null
        report = null
    }

    suspend fun refresh(preferred: File? = null) {
        val items = withContext(Dispatchers.IO) { library.entries() }
        pending = withContext(Dispatchers.IO) { library.downloads.list() }
        entries = items
        select(items.find { it.root == preferred } ?: items.firstOrNull())
    }

    LaunchedEffect(library) {
        try { refresh() }
        catch (e: CancellationException) { throw e }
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
                    job = null
                }
            }
        }
        job?.start()
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) start { refresh(library.install(null, uri)) }
    }

    fun inspect(run: Boolean, measure: Boolean = false) = start {
        val slot = checkNotNull(selectedEntry)
        if (!run) {
            val source = withContext(Dispatchers.IO) { Session.inspect(slot.open().absolutePath, limit) }
            declaration = source
            ports = source.signature
            return@start
        }
        val source = checkNotNull(declaration) { "Inspect the model before running it." }
        val placement = policy.second
        val inputs = edits.toMap()
        val axis = firstAxis
        val (signature, text, stats) = withContext(Dispatchers.Default) {
            val path = slot.open().absolutePath
            ensureActive()
            val before = if (measure) HostConditions(context, host) else null
            Session.open(path, diagnostics = measure, maxLoadBytes = limit, placement = placement, admission = host).use { session ->
                ensureActive()
                val plan = session.placement()
                val route = if (plan.mixed) "Mixed devices" else "Device · ${plan.device}:${plan.deviceIndex}"
                val detail = buildString {
                    val assignments = plan.regions ?: 1L
                    for (i in 0L until minOf(assignments, 8L)) {
                        val region = session.executionRegion(i)
                        append("\nProvider · ${region.provider} · ${region.device}:${region.deviceIndex}")
                        region.sourceNodes?.let { append(" · $it source nodes") }
                    }
                    if (assignments > 8) append("\n${assignments - 8} more regions")
                    plan.transfers?.let { append("\nPlanned transfers · $it") }
                    plan.fallbackReason?.let { append("\nCPU fallback · $it") }
                }
                val signature = source.usingDefaults(session.signature())
                val tensors = feeds(signature, inputs, axis)
                val names = signature.outputs.map { it.name }
                val samples = mutableListOf<Long>()
                var last: SessionDiagnostics? = null
                var text: String? = null
                val count = if (measure) 5 else 1
                repeat(count) { index ->
                    ensureActive()
                    val outputs = session.run(tensors, names)
                    ensureActive()
                    if (measure) {
                        val snapshot = session.diagnostics()
                        samples.add(checkNotNull(snapshot.lastRunNanoseconds))
                        last = snapshot
                    }
                    if (index == count - 1) text = "$route$detail\n${preview(outputs)}"
                }
                Triple(signature, text, last?.let {
                    Measurement(it, samples, checkNotNull(before), HostConditions(context, host))
                })
            }
        }
        ports = signature
        result = text
        report = stats
    }

    val transfer by library.transfer.collectAsState()
    val idle = job == null
    @Composable
    fun ModelContent() = Column(
        Modifier.verticalScroll(rememberScrollState()).padding(vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text("Models", style = MaterialTheme.typography.headlineMedium)
        Text("Offline library · 64 MiB per model")
        Text("Use trusted ONNX models. Local imports must be self-contained. Check the license before downloading. File size does not predict runtime memory.")
        message?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (!idle && transfer == null) TextButton({ job?.cancel() }) { Text("Cancel") }
        val items = entries ?: return@Column
        if (pending.isNotEmpty()) Text("Unfinished downloads", style = MaterialTheme.typography.titleMedium)
        for (item in pending) {
            val pin = item.files.firstOrNull()
            if (pin != null) {
                Text(pin.url.toString(), style = MaterialTheme.typography.bodySmall)
                Text("${item.files.size} files · ${item.files.sumOf { it.bytes }} bytes total")
                Button({
                    start { refresh(library.install(pin, null, companions = item.files.drop(1))) }
                }, enabled = idle) { Text("Resume download") }
            } else {
                Text("Unreadable download plan")
            }
            TextButton({
                start { withContext(Dispatchers.IO) { library.downloads.discard(item) } }
            }, enabled = idle) { Text("Discard download") }
        }
        val slot = selectedEntry
        if (items.isNotEmpty()) {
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
            if (slot.source == stories.model.url.toString()) {
                key(slot.root) { StoryLab(stories, slot.root, lifecycle, idle, ::start) }
            }
            Text(slot.label)
            slot.source?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
            Button({ inspect(false) }, enabled = idle) { Text("Inspect model") }
            TextButton({
                start {
                    withContext(Dispatchers.IO) { slot.delete() }
                    refresh()
                }
            }, enabled = idle) { Text("Delete from Models") }
            if (slot.assembled && declaration == null) Text("External weights installed")
            if (slot.packaged) {
                key(slot.root) { PackageGeneration(slot, idle, ::start) { job?.cancel() } }
            }
            if (slot.source == speech.url.toString()) {
                key(slot.root) { SpeechLab(speech, slot.root, lifecycle, idle, ::start) }
            }
            if (slot.source == vision.url.toString()) {
                key(slot.root) { PhotoLab(vision, slot.root, lifecycle, idle, ::start) }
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
                            start {
                                weights = withContext(Dispatchers.IO) {
                                    val task = currentCoroutineContext()
                                    HubGroup.plan(checkNotNull(slot.storedPlan()), slot.root, limit) { task.ensureActive() }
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
                            start {
                                library.complete(slot, group)
                                refresh(slot.root)
                            }
                        }, enabled = idle) { Text("Install weights") }
                    }
                } else if (external > 0) Text("Local file needs external weights. Import from Hugging Face or choose a self-contained model.")
                if (external == 0L && result == null) Text("Declarations only. Operator support and runtime memory remain unknown.")
            }
            ports?.let { signature ->
                Text("Inputs · leave blank for zeros", style = MaterialTheme.typography.titleMedium)
                if (signature.inputs.any { (it.shape?.firstOrNull() ?: 0L) < 0 }) {
                    OutlinedTextField(firstAxis, { firstAxis = it; result = null; report = null },
                        label = { Text("Dynamic first axis") }, enabled = idle, singleLine = true)
                }
                signature.inputs.forEach { port ->
                    Text(label(port) + if (port.hasInitializer == true) " · initializer" else "")
                    if (port.hasInitializer == true) return@forEach
                    OutlinedTextField(edits[port.name].orEmpty(), { edits[port.name] = it; result = null; report = null },
                        label = { Text("Comma-separated floats") }, enabled = idle)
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
                Button({ inspect(true) }, enabled = idle && (slot.packaged || slot.assembled || (external == 0L && weights?.files.isNullOrEmpty()))) { Text("Run locally") }
                OutlinedButton({ inspect(true, measure = true) }, enabled = idle && (slot.packaged || slot.assembled || (external == 0L && weights?.files.isNullOrEmpty()))) { Text("Measure 5 runs") }
                result?.let { Text(it) }
                report?.let { stats ->
                    Text("Local measurements", style = MaterialTheme.typography.titleMedium)
                    Text(stats.summary())
                    Text("One session, same inputs. Native times exclude transfer to the app. Only the final output is shown.")
                    TextButton({
                        val intent = Intent(Intent.ACTION_SEND).apply {
                            type = "text/plain"
                            putExtra(Intent.EXTRA_TEXT, stats.json())
                        }
                        activity.startActivity(Intent.createChooser(intent, "Share diagnostics"))
                    }) { Text("Share diagnostics") }
                }
            }
        } else {
            OutlinedButton({ start { refresh(library.install(null, null, bundled = example)) } }, enabled = idle) {
                Text("Add bundled ReLU")
            }
            val selected = plan
            Text("Hugging Face", style = MaterialTheme.typography.titleMedium)
            if (selected == null) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Source.entries.forEach { item ->
                        FilterChip(source == item, { source = item }, { Text(item.title) }, enabled = idle)
                    }
                }
                if (source == Source.Search) {
                    HubSearch(idle, ::start) { pin ->
                        storage = withContext(Dispatchers.IO) { library.inspect(pin).explanation }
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
                        val checked = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            val pin = HubArtifact.resolve(file.repository, file.filename, limit, file.revision) { task.ensureActive() }
                            pin to library.inspect(pin).explanation
                        }
                        storage = checked.second
                        plan = checked.first
                    }
                }, enabled = idle) { Text("Check Hub file") }
            } else {
                Text(selected.url.toString())
                Text(storage)
                Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
                Button({ start { refresh(library.install(selected, null)) } }, enabled = idle) { Text("Install model") }
                TextButton({ plan = null }, enabled = idle) { Text("Change file") }
            }
            Text("Photo classification", style = MaterialTheme.typography.titleMedium)
            Text("onnxmodelzoo/mobilenetv2-12 · 14 MB · Apache-2.0")
            Button({ start { refresh(library.install(vision, null)) } }, enabled = idle) { Text("Download MobileNetV2") }
            Text("English transcription", style = MaterialTheme.typography.titleMedium)
            Text("branchkit/nemo-ctc-en-conformer-small-onnx · 27 MB · CC BY 4.0")
            Button({ start { refresh(library.install(speech, null)) } }, enabled = idle) { Text("Download NeMo") }
            Text("Story completion", style = MaterialTheme.typography.titleMedium)
            Text("onnx-community/TinyStories-1M-ONNX · 16 MB including tokenizer · License unspecified")
            val links = androidx.compose.ui.platform.LocalUriHandler.current
            TextButton({ links.openUri("https://huggingface.co/onnx-community/TinyStories-1M-ONNX") }) {
                Text("Review model card")
            }
            Button({
                start { refresh(library.install(stories.model, null, companions = listOf(stories.tokenizer))) }
            }, enabled = idle) { Text("Download TinyStories") }
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = idle) { Text("Choose local ONNX or package") }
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

@Composable
private fun HubSearch(idle: Boolean, start: (suspend () -> Unit) -> Unit, choose: suspend (HubArtifact) -> Unit) {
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
    TextButton({ browser = null }, enabled = idle) { Text("Back to results") }
    OutlinedTextField(filter, { filter = it }, label = { Text("Filter ONNX files and packages") }, enabled = idle, singleLine = true)
    val files = remember(snapshot, filter) {
        snapshot.files.filter { supported(it.name) && it.name.contains(filter, true) }
    }
    if (files.isEmpty()) Text("No matching ONNX files or packages. Try a different filter or repository.")
    if (files.size > 20) Text("Showing 20 of ${files.size}. Narrow the filter to see more.")
    files.take(20).forEach { file ->
        val reason = when {
            file.bytes > limit -> "Over 64 MiB"
            file.bytes <= 0 -> "Empty file"
            file.sha256 == null -> "Missing SHA-256"
            else -> null
        }
        TextButton({
            start { choose(withContext(Dispatchers.Default) { snapshot.select(file.name, limit) }) }
        }, modifier = Modifier.testTag("file-${file.name}"), enabled = idle && reason == null) {
            Column {
                Text(file.name)
                Text(reason ?: "${file.bytes} bytes", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun PackageGeneration(slot: Entry, idle: Boolean, start: (suspend () -> Unit) -> Unit, stop: () -> Unit) {
    val host = LocalAdmission.current
    val demo = File(slot.root, generationExample).isFile
    var expanded by remember { mutableStateOf(demo) }
    var prompt by remember { mutableStateOf(if (demo) "user hello assistant" else "") }
    var response by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("") }
    var running by remember { mutableStateOf(false) }
    if (!expanded) {
        OutlinedButton({ expanded = true }, enabled = idle) { Text("Try text generation") }
        return
    }
    Text(if (demo) "Synthetic decoder · the sample prompt produces “reply”."
        else "Requires a packaged text decoder and tokenizer. Use the model’s prompt format.")
    OutlinedTextField(prompt, { prompt = it }, enabled = idle, label = { Text("Raw prompt") })
    if (running) {
        OutlinedButton(stop) { Text("Stop generation") }
    } else {
        Button({
            start {
                response = ""
                running = true
                status = "Loading decoder…"
                try {
                    val file = withContext(Dispatchers.IO) { slot.open() }
                    check(host.snapshot().limit > 0) { "Generation paused. Return to the foreground and retry." }
                    val model = GenerationModel.load(file)
                    try {
                        currentCoroutineContext().ensureActive()
                        status = "Generating…"
                        model.generate(prompt, maxNewTokens = 128).collect { event ->
                            check(host.snapshot().limit > 0) { "Generation paused. Return to the foreground and retry." }
                            when (event) {
                                is GenerationEvent.Token -> response += event.text
                                is GenerationEvent.Finished -> status = "Finished · ${event.reason}"
                            }
                        }
                    } finally {
                        model.close()
                        withContext(NonCancellable) { model.awaitClosed() }
                    }
                } catch (error: CancellationException) {
                    status = "Stopped"
                    throw error
                } catch (error: Exception) {
                    status = error.message ?: "Could not generate. Check the package and prompt."
                } finally {
                    running = false
                }
            }
        }, enabled = idle && prompt.isNotBlank()) { Text("Generate up to 128 tokens") }
    }
    if (response.isNotEmpty()) Text(response, Modifier.testTag("generation-output"))
    if (status.isNotEmpty()) Text(status, style = MaterialTheme.typography.bodySmall)
}
