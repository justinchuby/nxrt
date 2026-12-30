package ai.nxrt.playground

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import kotlin.math.abs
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
    var prediction by remember { mutableStateOf<DigitResult?>(null) }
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

    val colors = MaterialTheme.colorScheme
    val drawn = pixels.contains(1f)
    Column(Modifier.verticalScroll(rememberScrollState()).padding(20.dp).widthIn(max = 440.dp).fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Draw a single digit from 0 to 9 in the center.", color = colors.onSurfaceVariant)
        model?.let { entry ->
            Surface(
                modifier = Modifier.align(Alignment.CenterHorizontally).widthIn(max = 352.dp)
                    .fillMaxWidth().aspectRatio(1f),
                shape = RoundedCornerShape(24.dp),
                border = BorderStroke(1.dp, colors.outlineVariant)
            ) {
                Canvas(Modifier.fillMaxSize().semantics {
                    contentDescription = "Handwriting area"
                    stateDescription = if (drawn) "Drawing present" else "Empty"
                }.pointerInput(task) {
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
                        val origin = Offset(i % 28 * step, i / 28 * step)
                        if (v > 0) drawRect(colors.onSurface, origin, Size(step + 0.5f, step + 0.5f))
                        else drawCircle(colors.onSurfaceVariant.copy(alpha = 0.22f), 0.85.dp.toPx(),
                            origin + Offset(step / 2, step / 2))
                    }
                    if (!drawn) {
                        val path = Path().apply {
                            moveTo(step * 10, step * 15)
                            cubicTo(step * 17, step * 8, step * 16, step * 11, step * 13, step * 15)
                            cubicTo(step * 10, step * 19, step * 17, step * 12, step * 16, step * 15)
                            quadraticTo(step * 15, step * 17, step * 18, step * 15)
                        }
                        drawPath(path, colors.primary.copy(alpha = 0.45f),
                            style = Stroke(3.dp.toPx(), cap = StrokeCap.Round))
                    }
                }
            }
            FlowRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                TextButton(onClick = {
                    for (row in 4..23) for (col in 13..15) pixels[row * 28 + col] = 1f
                    prediction = null
                    message = null
                }, enabled = task == null && !drawn) { Text("Use sample 1") }
                TextButton(onClick = { pixels.fill(0f); prediction = null; message = null },
                    enabled = task == null && drawn) { Text("Clear") }
            }
            prediction?.let { ResultCard(it) }
            task?.let { job ->
                LinearProgressIndicator(Modifier.fillMaxWidth())
                TextButton(onClick = { job.cancel() }) { Text("Cancel") }
            } ?: run {
                if (ready) {
                    Button(onClick = {
                        val values = pixels.toFloatArray()
                        start { prediction = withContext(Dispatchers.IO) { entry.classify(values, host) } }
                    }, modifier = Modifier.fillMaxWidth().heightIn(min = 54.dp), enabled = drawn) {
                        Text("Recognize")
                    }
                } else {
                    Button(onClick = {
                        start {
                            withContext(Dispatchers.IO) { entry.download() }
                            ready = true
                        }
                    }, modifier = Modifier.fillMaxWidth().heightIn(min = 54.dp)) {
                        Text("Download from Hugging Face", textAlign = TextAlign.Center)
                    }
                }
            }
            message?.let {
                Text(it, Modifier.semantics { liveRegion = LiveRegionMode.Polite }, color = colors.error)
            }
            Text(if (ready) "Installed · Runs offline" else
                "One download · ${android.text.format.Formatter.formatShortFileSize(context, entry.bytes.toLong())} · Drawings stay on device",
                style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant)
            HorizontalDivider()
            Text("${entry.repository} · ${entry.license} · ${entry.revision.take(8)}",
                style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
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
                }) { Text("Delete model", color = colors.error) }
            }
        } ?: run {
            if (task != null) LinearProgressIndicator(Modifier.fillMaxWidth())
            message?.let { Text(it, color = colors.error) }
        }
    }
}

@Composable
private fun ResultCard(result: DigitResult) {
    val colors = MaterialTheme.colorScheme
    val peak = result.scores.maxOf { abs(it) }.coerceAtLeast(Float.MIN_VALUE)
    Surface(shape = RoundedCornerShape(20.dp), color = colors.primaryContainer) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("Prediction  ${result.winner}", Modifier.semantics {
                liveRegion = LiveRegionMode.Polite
                heading()
            }, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text("Top model scores", style = MaterialTheme.typography.labelMedium)
            for (index in result.scores.indices.sortedByDescending { result.scores[it] }.take(3)) {
                val score = result.scores[index]
                Row(Modifier.fillMaxWidth().semantics(mergeDescendants = true) {},
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text(index.toString(), fontWeight = FontWeight.Bold)
                    Canvas(Modifier.weight(1f).height(16.dp)) {
                        val x = center.x * (1 + score / peak)
                        drawLine(colors.onPrimaryContainer.copy(alpha = 0.15f), Offset(0f, center.y),
                            Offset(size.width, center.y), 6.dp.toPx(), StrokeCap.Round)
                        drawLine(colors.primary, center, Offset(x, center.y), 6.dp.toPx(), StrokeCap.Round)
                        drawLine(colors.onPrimaryContainer, Offset(center.x, 0f), Offset(center.x, size.height), 1.dp.toPx())
                    }
                    Text("%.2f".format(score), Modifier.widthIn(min = 54.dp), textAlign = TextAlign.End)
                }
            }
        }
    }
}
