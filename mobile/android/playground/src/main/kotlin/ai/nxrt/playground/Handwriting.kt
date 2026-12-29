package ai.nxrt.playground

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.*
import androidx.compose.ui.unit.dp
import kotlin.math.ceil
import kotlin.math.floor
import kotlinx.coroutines.*
import org.json.JSONObject

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun Handwriting(lifecycle: androidx.lifecycle.Lifecycle) {
    val host = LocalAdmission.current
    val context = LocalContext.current.applicationContext
    val scope = rememberCoroutineScope()
    val pixels = remember { mutableStateListOf<Float>().apply { repeat(784) { add(0f) } } }
    var model by remember { mutableStateOf<DigitModel?>(null) }
    var ready by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }
    var prediction by remember { mutableStateOf<Int?>(null) }
    var task by remember { mutableStateOf<Job?>(null) }

    StopWork(lifecycle) { task?.cancel() }

    fun start(work: suspend () -> Unit) {
        if (task != null) return
        message = null
        val job = scope.launch(start = CoroutineStart.LAZY) {
            try { work() }
            catch (error: CancellationException) { throw error }
            catch (error: Exception) { message = error.message ?: error.javaClass.simpleName }
            finally { task = null }
        }
        task = job
        job.start()
    }

    LaunchedEffect(context) {
        start {
            val entry = withContext(Dispatchers.IO) {
                val json = context.assets.open("mnist.json").bufferedReader().use { it.readText() }
                DigitModel(JSONObject(json), context.noBackupFilesDir)
            }
            model = entry
            ready = withContext(Dispatchers.IO) {
                entry.file.exists() && run { entry.checkLocal(); true }
            }
        }
    }

    Column(
        Modifier.verticalScroll(rememberScrollState()).padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text("Handwritten digits", style = MaterialTheme.typography.headlineMedium)
        model?.let { entry ->
            Text(if (ready) "Installed · Runs offline" else "Hugging Face · ${entry.bytes} bytes")
            Text("${entry.repository} · ${entry.license} · ${entry.revision.take(8)}")
            Text("Draw one digit in the middle. Leave a little space around it.")
            Canvas(Modifier.widthIn(max = 420.dp).fillMaxWidth().aspectRatio(1f)
                .background(Color.Black).semantics {
                    contentDescription = "Handwriting area"
                    stateDescription = if (pixels.contains(1f)) "Drawing present" else "Empty"
                }
                .pointerInput(task) {
                    if (task != null) return@pointerInput
                    detectDragGestures { change, delta ->
                        change.consume()
                        prediction = null
                        val step = size.width / 28f
                        val count = ceil(delta.getDistance() / step).toInt().coerceAtLeast(1)
                        for (i in 0..count) {
                            val point = (change.position - delta * (i.toFloat() / count)) / step
                            val x = floor(point.x).toInt()
                            val y = floor(point.y).toInt()
                            for (r in y-1..y+1) for (c in x-1..x+1) {
                                if (r in 0..27 && c in 0..27) pixels[r * 28 + c] = 1f
                            }
                        }
                    }
                }) {
                val step = size.width / 28
                pixels.forEachIndexed { i, v ->
                    if (v > 0) drawRect(Color.White, Offset(i % 28 * step, i / 28 * step),
                        Size(step + 0.5f, step + 0.5f))
                }
            }
            if (ready) {
                TextButton(onClick = {
                    for (row in 4..23) for (col in 13..15) pixels[row * 28 + col] = 1f
                    prediction = null
                    message = null
                }, enabled = task == null && !pixels.contains(1f)) { Text("Use sample 1") }
                prediction?.let {
                    Text("Prediction  $it", Modifier.semantics {
                        liveRegion = LiveRegionMode.Polite
                        heading()
                    }, style = MaterialTheme.typography.headlineMedium)
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton(onClick = { pixels.fill(0f); prediction = null }, enabled = task == null) {
                        Text("Clear")
                    }
                    Button(onClick = {
                        val values = pixels.toFloatArray()
                        start { prediction = withContext(Dispatchers.IO) { entry.classify(values, host) } }
                    }, enabled = task == null && pixels.contains(1f)) { Text("Recognize") }
                }
            } else if (task == null) {
                Text("Download once. Your drawing stays on this device.")
                FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton(onClick = { pixels.fill(0f) }) { Text("Clear") }
                    Button(onClick = {
                        start {
                            withContext(Dispatchers.IO) { entry.download() }
                            ready = true
                        }
                    }) { Text("Download from Hugging Face") }
                }
            }
            if (task == null && entry.file.exists()) {
                TextButton(onClick = {
                    start {
                        withContext(Dispatchers.IO) {
                            check(entry.file.delete()) { "Could not delete the model. Retry." }
                        }
                        ready = false
                        prediction = null
                        pixels.fill(0f)
                    }
                }) { Text("Delete model") }
            }
        }
        task?.let { job ->
            LinearProgressIndicator()
            TextButton(onClick = { job.cancel() }) { Text("Cancel") }
        }
        message?.let {
            Text(it, Modifier.semantics { liveRegion = LiveRegionMode.Polite }, color = MaterialTheme.colorScheme.error)
        }
    }
}
