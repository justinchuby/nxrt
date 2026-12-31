package ai.nxrt.playground

import ai.nxrt.InvocationSession
import ai.nxrt.StateOwner
import ai.nxrt.StateValue
import ai.nxrt.Tensor
import android.content.Context
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel

private enum class Graph(val title: String, val file: String, val port: String, val output: String) {
    SUM("Accumulator", "accumulator", "prior", "sum"),
    ATTENTION("KV attention", "history", "history", "y");

    fun inputs(first: Boolean) = when (this) {
        SUM -> mapOf("delta" to Tensor.floats(longArrayOf(1), floatArrayOf(if (first) 2f else -1f)))
        ATTENTION -> mapOf("x" to Tensor.floats(longArrayOf(1, 1, 1, 2),
            if (first) floatArrayOf(2f, 4f) else floatArrayOf(0f, 0f)))
    }
}

private enum class Action { FIRST, SECOND, SAVE, RESTORE }
private data class Version(val pin: StateValue, val step: Int, val value: String) {
    val summary get() = "Step $step · $value"
}

// A bookmark aliases the immutable pin until the live version advances.
// Transfer only display data to Compose. Release all pins on the native thread.
private suspend fun drive(
    session: InvocationSession, graph: Graph, actions: Channel<Action>,
    display: (String, String?, Boolean, String?) -> Unit
) {
    val initial = when (graph) {
        Graph.SUM -> session.initial(graph.port, mapOf("total" to Tensor.floats(longArrayOf(1), floatArrayOf(3f))))
        Graph.ATTENTION -> session.empty(graph.port)
    }
    var live = Version(initial, 0, if (graph == Graph.SUM) "3" else "Empty")
    var saved: Version? = null
    try {
        var failure: String? = null
        while (true) {
            withContext(Dispatchers.Main.immediate) {
                display(live.summary, saved?.summary, graph == Graph.ATTENTION && live.step == 8, failure)
            }
            val action = actions.receive()
            failure = null
            when (action) {
                Action.SAVE -> {
                    if (saved !== live) saved?.pin?.close()
                    saved = live
                }
                Action.RESTORE -> {
                    val previous = saved ?: continue
                    if (previous !== live) live.pin.close()
                    live = previous
                }
                Action.FIRST, Action.SECOND -> try {
                    val inputs = graph.inputs(action == Action.FIRST)
                    val next = session.invoke(inputs, mapOf(graph.port to live.pin), listOf(graph.output)).use { result ->
                        val text = result.tensors.getValue(graph.output).toFloatArray().joinToString { number ->
                            if (number == number.toInt().toFloat()) number.toInt().toString()
                            else "%.3g".format(Locale.ROOT, number)
                        }
                        currentCoroutineContext().ensureActive()
                        Version(result.takeState("next"), live.step + 1, text)
                    }
                    if (live !== saved) live.pin.close()
                    live = next
                } catch (cancel: CancellationException) {
                    throw cancel
                } catch (error: Exception) {
                    failure = error.message ?: error.javaClass.simpleName
                }
            }
        }
    } finally {
        if (saved !== live) saved?.pin?.close()
        live.pin.close()
    }
}

private suspend fun runGraph(
    context: Context, graph: Graph, actions: Channel<Action>, host: ai.nxrt.ConcurrencyLimiter,
    display: (String, String?, Boolean, String?) -> Unit
) {
    val file = File.createTempFile("state", ".onnx.textproto", context.cacheDir)
    try {
        context.assets.open("${graph.file}.onnx.textproto").use { stream ->
            file.outputStream().use { stream.copyTo(it) }
        }
        val owner = if (graph == Graph.SUM) StateOwner.tensorBundle() else StateOwner.kvCache(8)
        owner.use {
            InvocationSession.open(file.absolutePath, mapOf(graph.port to owner), admission = host).use { session ->
                drive(session, graph, actions, display)
            }
        }
    } finally {
        file.delete()
    }
}

@Composable
internal fun StateLab(lifecycle: Lifecycle) {
    var graph by remember { mutableStateOf(Graph.SUM) }
    var revision by remember { mutableIntStateOf(0) }
    var active by remember { mutableStateOf(lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                active = false
                revision++
            }
            if (event == Lifecycle.Event.ON_START) active = true
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    Column(
        Modifier.safeDrawingPadding().verticalScroll(rememberScrollState()).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Text("State Lab", style = MaterialTheme.typography.headlineMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Graph.entries.forEach { choice ->
                FilterChip(selected = graph == choice, onClick = { graph = choice }, label = { Text(choice.title) })
            }
        }
        if (active) key(graph, revision) { StateRun(graph) { revision++ } }
        Text("Offline · Native CPU", style = MaterialTheme.typography.titleSmall)
        Text("Switching models, leaving this tab or backgrounding the app clears both versions.")
    }
}

@Composable
private fun StateRun(graph: Graph, reset: () -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    val actions = remember { Channel<Action>(1) }
    var live by remember { mutableStateOf<String?>(null) }
    var saved by remember { mutableStateOf<String?>(null) }
    var full by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(true) }
    var error by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) {
        try {
            Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
                withContext(worker) {
                    runGraph(context, graph, actions, host) { value, bookmark, atLimit, failure ->
                        live = value
                        saved = bookmark
                        full = atLimit
                        error = failure
                        busy = false
                    }
                }
            }
        } catch (cancel: CancellationException) {
            throw cancel
        } catch (failure: Exception) {
            error = failure.message ?: failure.javaClass.simpleName
        } finally {
            actions.close()
        }
    }
    fun submit(action: Action) {
        if (!busy && actions.trySend(action).isSuccess) busy = true
    }
    val sum = graph == Graph.SUM
    Text(if (sum) "Start at 3. Each step feeds the previous total back into the graph."
        else "Append [2, 4], then [0, 0]. The zero query returns the mean of all rows. Limit 8 rows.")
    Card(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            live?.let { Text(it, style = MaterialTheme.typography.headlineSmall) }
            saved?.let { Text("Saved · $it") }
            if (busy && error == null) LinearProgressIndicator()
            error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        }
    }
    if (full) Text("History full. Restore a shorter prefix or reset.")
    else Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button({ submit(Action.FIRST) }, enabled = !busy, modifier = Modifier.weight(1f)) {
            Text(if (sum) "Add 2" else "Append [2, 4]")
        }
        Button({ submit(Action.SECOND) }, enabled = !busy, modifier = Modifier.weight(1f)) {
            Text(if (sum) "Subtract 1" else "Append [0, 0]")
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton({ submit(Action.SAVE) }, enabled = !busy) { Text("Save branch") }
        OutlinedButton({ submit(Action.RESTORE) }, enabled = !busy && saved != null) { Text("Restore branch") }
    }
    TextButton(reset) { Text("Reset state") }
    Text("Save keeps one immutable version. Restore it to try another input from that point.")
}
