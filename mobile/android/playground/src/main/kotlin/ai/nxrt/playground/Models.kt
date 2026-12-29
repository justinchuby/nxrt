package ai.nxrt.playground

import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.HubArtifact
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
import androidx.compose.ui.unit.dp
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import kotlinx.coroutines.*
import org.json.JSONArray
import org.json.JSONObject

private val devicePolicies = listOf(
    "Automatic" to PlacementPolicy.Automatic,
    "CPU only" to PlacementPolicy.Require(ExecutionDevice.CPU),
    "Prefer QNN" to PlacementPolicy.Prefer(ExecutionDevice.QNN),
    "Require QNN" to PlacementPolicy.Require(ExecutionDevice.QNN)
)

private const val limit = 64L * 1024 * 1024

/** Publish the selected model and its pin together. Never run a file on import. */
private class Slot(private val context: Context) {
    private val root = File(context.noBackupFilesDir, "ModelLab")
    val exists get() = root.isDirectory

    fun inspect(plan: HubArtifact) = plan.inspectInstall(
        try { android.os.StatFs(context.noBackupFilesDir.path).availableBytes }
        catch (_: IllegalArgumentException) { null }
    )

    suspend fun install(plan: HubArtifact?, uri: Uri?) = withContext(Dispatchers.IO) {
        val stage = Files.createTempDirectory(context.noBackupFilesDir.toPath(), "selection").toFile()
        try {
            val task = currentCoroutineContext()
            if (plan != null) {
                val report = inspect(plan)
                check((report.shortfallBytes ?: 0L) == 0L) { report.explanation }
                plan.download(stage) { task.ensureActive() }
                File(stage, "hub.json").writeText(plan.descriptor)
            } else {
                val input = context.contentResolver.openInputStream(requireNotNull(uri))
                    ?: error("Cannot open the selected file. Check your read permission.")
                input.use {
                    File(stage, "local.onnx").outputStream().use { output ->
                        val buffer = ByteArray(65536)
                        var total = 0L
                        while (true) {
                            task.ensureActive()
                            val n = input.read(buffer)
                            if (n < 0) break
                            total += n
                            require(total <= limit) { "Choose an ONNX file up to 64 MiB." }
                            output.write(buffer, 0, n)
                        }
                        require(total > 0) { "Empty file. Choose a binary ONNX model." }
                    }
                }
            }
            task.ensureActive()
            Files.move(stage.toPath(), root.toPath(), StandardCopyOption.ATOMIC_MOVE)
            Unit
        } finally {
            stage.deleteRecursively()
        }
    }

    fun storedPlan(): HubArtifact? {
        val pin = File(root, "hub.json")
        return if (pin.isFile) HubArtifact(pin.readText(), limit) else null
    }

    fun open(): File = storedPlan()?.open(root) ?: File(root, "local.onnx")

    fun delete() {
        check(root.deleteRecursively()) { "Could not delete the local model. Check storage and retry." }
    }
}

private fun label(port: ModelPort): String {
    val type = if (port.dtype == 1) "Float32" else "ONNX type ${port.dtype}"
    val shape = port.shape?.joinToString(" × ") { if (it < 0) "s${-it}" else it.toString() }
        ?.ifEmpty { "scalar" } ?: "unknown rank"
    return "${port.name} · $type · $shape"
}

internal fun feeds(signature: ModelSignature, edits: Map<String, String>): Map<String, Tensor> {
    var remaining = 1_000_000L
    return signature.inputs.associate { port ->
        val shape = port.shape
        require(port.dtype == 1 && shape != null && shape.all { it >= 0 }) {
            "The editor needs fixed Float32 inputs. Use the SDK for ${port.name}."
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
private class Measurement(val session: SessionDiagnostics, val samples: List<Long>) {
    fun json() = JSONObject().apply {
        put("schema", "nxrt.mobile.run.v1")
        put("platform", "Android")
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
        """.trimIndent()
    }
}

@Composable
internal fun Models(lifecycle: Lifecycle) {
    val activity = LocalContext.current
    val context = activity.applicationContext
    val slot = remember { Slot(context) }
    val scope = rememberCoroutineScope()
    var repo by remember { mutableStateOf("onnxmodelzoo/mnist-12") }
    var revision by remember { mutableStateOf("main") }
    var filename by remember { mutableStateOf("mnist-12.onnx") }
    var policy by remember { mutableStateOf(devicePolicies.first()) }
    var storage by remember { mutableStateOf("") }
    var plan by remember { mutableStateOf<HubArtifact?>(null) }
    var installed by remember { mutableStateOf(slot.exists) }
    var job by remember { mutableStateOf<Job?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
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
                installed = slot.exists
                job = null
            }
        }
        job?.start()
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) start { slot.install(null, uri); plan = null }
    }

    fun inspect(run: Boolean, measure: Boolean = false) = start {
        if (!run) {
            val source = withContext(Dispatchers.IO) { Session.inspect(slot.open().absolutePath, limit) }
            declaration = source
            ports = source.signature
            return@start
        }
        val source = checkNotNull(declaration) { "Inspect the model before running it." }
        val placement = policy.second
        val inputs = edits.toMap()
        val (signature, text, stats) = withContext(Dispatchers.Default) {
            val path = slot.open().absolutePath
            ensureActive()
            Session.open(path, diagnostics = measure, maxLoadBytes = limit, placement = placement).use { session ->
                ensureActive()
                val plan = session.placement()
                val route = if (plan.mixed) "Mixed devices" else "Device · ${plan.device}:${plan.deviceIndex}"
                val detail = plan.fallbackReason?.let { "\nCPU fallback · $it" }.orEmpty()
                val signature = source.usingDefaults(session.signature())
                val tensors = feeds(signature, inputs)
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
                Triple(signature, text, last?.let { Measurement(it, samples) })
            }
        }
        ports = signature
        result = text
        report = stats
    }

    val idle = job == null
    Column(
        Modifier.safeDrawingPadding().imePadding().verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text("Models", style = MaterialTheme.typography.headlineMedium)
        Text("One offline model · 64 MiB file limit")
        Text("Use trusted, self-contained ONNX files. Check the license before downloading. File size does not predict runtime memory.")
        message?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (!idle) TextButton({ job?.cancel() }) { Text("Cancel") }
        if (installed) {
            val source by produceState("Reading source…", slot) {
                value = withContext(Dispatchers.IO) {
                    runCatching { slot.storedPlan()?.url?.toString() ?: "Local ONNX file" }
                        .getOrDefault("Cannot read the saved source. Inspect for details.")
                }
            }
            Text(source, style = MaterialTheme.typography.bodySmall)
            Button({ inspect(false) }, enabled = idle) { Text("Inspect model") }
            TextButton({
                start {
                    withContext(Dispatchers.IO) { slot.delete() }
                    declaration = null
                    ports = null
                    edits.clear()
                }
            }, enabled = idle) { Text("Delete from Models") }
            val external = declaration?.externalInitializerTensors ?: 0L
            declaration?.let {
                Text("Source IR ${it.irVersion} · opset ${it.defaultOpset.takeIf { v -> v > 0 } ?: "unknown"}")
                if (external > 0) Text("Missing external weights ($external tensors). Choose a self-contained ONNX file.")
                else if (result == null) Text("Declarations only. Operator support and runtime memory remain unknown.")
            }
            ports?.let { signature ->
                Text("Inputs · leave blank for zeros", style = MaterialTheme.typography.titleMedium)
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
                Button({ inspect(true) }, enabled = idle && external == 0L) { Text("Run locally") }
                OutlinedButton({ inspect(true, measure = true) }, enabled = idle && external == 0L) { Text("Measure 5 runs") }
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
            val selected = plan
            Text("Hugging Face", style = MaterialTheme.typography.titleMedium)
            if (selected == null) {
                OutlinedTextField(repo, { repo = it }, label = { Text("Repository") }, enabled = idle, singleLine = true)
                OutlinedTextField(revision, { revision = it }, label = { Text("Revision") }, enabled = idle, singleLine = true)
                OutlinedTextField(filename, { filename = it }, label = { Text("File path") }, enabled = idle, singleLine = true)
                Button({
                    start {
                        require(filename.endsWith(".onnx", true)) { "Select a binary .onnx file." }
                        val checked = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            val pin = HubArtifact.resolve(repo, filename, limit, revision) { task.ensureActive() }
                            pin to slot.inspect(pin).explanation
                        }
                        storage = checked.second
                        plan = checked.first
                    }
                }, enabled = idle) { Text("Check Hub file") }
            } else {
                Text(selected.url.toString())
                Text(storage)
                Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
                Button({ start { slot.install(selected, null); plan = null } }, enabled = idle) { Text("Install model") }
                TextButton({ plan = null }, enabled = idle) { Text("Change file") }
            }
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = idle) { Text("Choose local ONNX") }
        }
    }
}
