package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.ModelPort
import ai.nxrt.ModelSignature
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import android.net.Uri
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

private const val limit = 64L * 1024 * 1024

/** Publish the selected model and its pin together. Never run a file on import. */
private class Slot(private val context: Context) {
    private val root = File(context.noBackupFilesDir, "ModelLab")
    val exists get() = root.isDirectory

    suspend fun install(plan: HubArtifact?, uri: Uri?) = withContext(Dispatchers.IO) {
        val stage = Files.createTempDirectory(context.noBackupFilesDir.toPath(), "selection").toFile()
        try {
            val task = currentCoroutineContext()
            if (plan != null) {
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

@Composable
internal fun Models() {
    val context = LocalContext.current.applicationContext
    val slot = remember { Slot(context) }
    val scope = rememberCoroutineScope()
    var repo by remember { mutableStateOf("onnxmodelzoo/mnist-12") }
    var revision by remember { mutableStateOf("main") }
    var filename by remember { mutableStateOf("mnist-12.onnx") }
    var plan by remember { mutableStateOf<HubArtifact?>(null) }
    var installed by remember { mutableStateOf(slot.exists) }
    var job by remember { mutableStateOf<Job?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var ports by remember { mutableStateOf<ModelSignature?>(null) }
    var result by remember { mutableStateOf<String?>(null) }
    val edits = remember { mutableStateMapOf<String, String>() }

    fun start(action: suspend () -> Unit) {
        if (job != null) return
        message = null
        result = null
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

    fun inspect(run: Boolean) = start {
        val inputs = edits.toMap()
        val (signature, text) = withContext(Dispatchers.Default) {
            Session.open(slot.open().absolutePath).use { session ->
                val signature = session.signature()
                val text = if (!run) null else preview(
                    session.run(feeds(signature, inputs), signature.outputs.map { it.name })
                )
                signature to text
            }
        }
        ports = signature
        result = text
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
                    ports = null
                    edits.clear()
                }
            }, enabled = idle) { Text("Delete from Models") }
            ports?.let { signature ->
                Text("Inputs · leave blank for zeros", style = MaterialTheme.typography.titleMedium)
                signature.inputs.forEach { port ->
                    Text(label(port))
                    OutlinedTextField(edits[port.name].orEmpty(), { edits[port.name] = it; result = null },
                        label = { Text("Comma-separated floats") }, enabled = idle)
                }
                Text("Outputs", style = MaterialTheme.typography.titleMedium)
                signature.outputs.forEach { Text(label(it)) }
                Button({ inspect(true) }, enabled = idle) { Text("Run locally") }
                result?.let { Text(it) }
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
                        plan = withContext(Dispatchers.IO) {
                            val task = currentCoroutineContext()
                            HubArtifact.resolve(repo, filename, limit, revision) { task.ensureActive() }
                        }
                    }
                }, enabled = idle) { Text("Check Hub file") }
            } else {
                Text(selected.url.toString())
                Text("${selected.bytes} bytes · allow twice that space during installation")
                Button({ start { slot.install(selected, null); plan = null } }, enabled = idle) { Text("Install model") }
                TextButton({ plan = null }, enabled = idle) { Text("Change file") }
            }
            OutlinedButton({ picker.launch(arrayOf("*/*")) }, enabled = idle) { Text("Choose local ONNX") }
        }
    }
}
