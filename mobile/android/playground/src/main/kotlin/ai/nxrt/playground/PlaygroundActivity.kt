package ai.nxrt.playground

import ai.nxrt.NxrtLibraryException
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.viewModels
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.ViewModel
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.*
import androidx.compose.ui.unit.dp
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

// A trim can arrive after onSaveInstanceState. Keep the gate through a
// configuration change even when the saved bundle predates the warning.
// Never retain the Activity, grant, model inputs or state pins here.
internal class PressureGate(private val state: SavedStateHandle) : ViewModel() {
    var paused by mutableStateOf(state.get<Boolean>("paused") ?: false)
        private set

    fun update(value: Boolean) {
        state["paused"] = value
        paused = value
    }
}

class PlaygroundActivity : ComponentActivity() {
    private val gate by viewModels<PressureGate>()
    private var activeHost: PlaygroundHost? = null

    override fun onStart() {
        activeHost?.start()
        super.onStart()
    }

    override fun onStop() {
        activeHost?.stop()
        super.onStop()
    }

    override fun onDestroy() {
        activeHost?.retire()
        super.onDestroy()
    }

    @Deprecated("Legacy Android memory signal")
    override fun onLowMemory() {
        super.onLowMemory()
        activeHost?.memoryWarning()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val host = try {
            PlaygroundHost(this, gate.paused) { gate.update(true) }
        } catch (error: NxrtLibraryException) {
            setContent {
                MaterialTheme {
                    Column(Modifier.safeDrawingPadding().verticalScroll(rememberScrollState()).padding(24.dp),
                        verticalArrangement = Arrangement.spacedBy(16.dp)) {
                        Text("NXRT unavailable", style = MaterialTheme.typography.headlineMedium)
                        Text(error.message.orEmpty())
                    }
                }
            }
            return
        }
        activeHost = host
        addOnTrimMemoryListener { host.trim(it) }
        setContent {
            MaterialTheme {
                if (gate.paused) {
                    Column(Modifier.safeDrawingPadding().padding(24.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
                        Text("Inference paused", style = MaterialTheme.typography.headlineMedium)
                        Text("Memory pressure stopped new work. Temporary inputs and State Lab branches were cleared. Installed models are still available.")
                        Button({ host.restart(); gate.update(false) }) { Text("Start fresh") }
                    }
                } else CompositionLocalProvider(LocalAdmission provides checkNotNull(host.grant)) {
                    Tabs()
                }
            }
        }
    }

    @Composable
    private fun Tabs() {
        var tab by remember { mutableIntStateOf(0) }
        Scaffold(
            bottomBar = {
                NavigationBar {
                    NavigationBarItem(tab == 0, { tab = 0 }, { Text("✎", Modifier.clearAndSetSemantics {}) }, label = { Text("Digits") })
                    NavigationBarItem(tab == 1, { tab = 1 }, { Text("□", Modifier.clearAndSetSemantics {}) }, label = { Text("Models") })
                    NavigationBarItem(tab == 2, { tab = 2 }, { Text("⑂", Modifier.clearAndSetSemantics {}) }, label = { Text("State Lab") })
                    NavigationBarItem(tab == 3, { tab = 3 }, { Text("∑", Modifier.clearAndSetSemantics {}) }, label = { Text("Tensor Lab") })
                }
            }
        ) { insets ->
            Box(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets)) {
                when (tab) {
                    0 -> Handwriting(lifecycle)
                    1 -> Models(this@PlaygroundActivity.lifecycle)
                    2 -> StateLab(this@PlaygroundActivity.lifecycle)
                    else -> TensorLab(lifecycle)
                }
            }
        }
    }
}

private suspend fun infer(context: Context, values: FloatArray, host: ai.nxrt.ConcurrencyLimiter): FloatArray =
    withContext(Dispatchers.IO) {
        val file = File.createTempFile("relu", ".onnx.textproto", context.cacheDir)
        try {
            context.assets.open("relu.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            // No suspensions between open and release. The session stays on its owner thread.
            Session.open(file.absolutePath, admission = host).use { session ->
                val x = Tensor.floats(longArrayOf(1, 4), values)
                session.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray()
            }
        } finally {
            file.delete()
        }
    }

@Composable
private fun TensorLab(lifecycle: androidx.lifecycle.Lifecycle) {
    val host = LocalAdmission.current
    val context = LocalContext.current.applicationContext
    val input = remember { mutableStateListOf(-1f, 0f, 2f, 3f) }
    var running by remember { mutableStateOf(true) }
    var output by remember { mutableStateOf<FloatArray?>(null) }
    var failure by remember { mutableStateOf<String?>(null) }
    StopWork(lifecycle) { running = false }
    LaunchedEffect(running) {
        if (!running) return@LaunchedEffect
        output = null
        failure = null
        try {
            output = infer(context, input.toFloatArray(), host)
        } catch (cancel: CancellationException) {
            throw cancel
        } catch (error: Exception) {
            failure = error.message ?: error.javaClass.simpleName
        } finally {
            running = false
        }
    }
    Column(
        Modifier.safeDrawingPadding().verticalScroll(rememberScrollState()).padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("NXRT Playground", style = MaterialTheme.typography.headlineMedium)
        Text("ReLU  ·  Float32  ·  1 × 4  ·  CPU")
        Text("This model runs offline. Try a negative input and see which values pass through.")
        input.forEachIndexed { i, value ->
            val label = "Input X${i + 1}"
            Text("$label    ${value.toInt()}", Modifier.clearAndSetSemantics {})
            Slider(
                value = value,
                onValueChange = { input[i] = it.roundToInt().toFloat(); output = null },
                modifier = Modifier.semantics {
                    contentDescription = label
                    stateDescription = value.toInt().toString()
                },
                valueRange = -10f..10f, steps = 19, enabled = !running
            )
        }
        Button(onClick = { running = true }, enabled = !running) {
            Text(if (running) "Running…" else "Run on device")
        }
        output?.let { values ->
            val labels = values.mapIndexed { i, value -> "Y${i + 1} = $value" }
            val result = if (androidx.compose.ui.platform.LocalDensity.current.fontScale > 1.3f)
                labels.joinToString("\n") else values.joinToString("    ")
            Text("Output Y\n$result", Modifier.semantics {
                contentDescription = labels.joinToString(", ")
                liveRegion = LiveRegionMode.Polite
            }, style = MaterialTheme.typography.titleLarge)
        }
        failure?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    }
}

@Composable
internal fun StopWork(lifecycle: androidx.lifecycle.Lifecycle, cancel: () -> Unit) {
    val latest by rememberUpdatedState(cancel)
    DisposableEffect(lifecycle) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            if (event == androidx.lifecycle.Lifecycle.Event.ON_STOP) latest()
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
}
