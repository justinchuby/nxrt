package ai.nxrt.playground

import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class PlaygroundActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                var tab by remember { mutableIntStateOf(0) }
                Scaffold(
                    bottomBar = {
                        NavigationBar {
                            NavigationBarItem(tab == 0, { tab = 0 }, { Text("✎") }, label = { Text("Digits") })
                            NavigationBarItem(tab == 1, { tab = 1 }, { Text("□") }, label = { Text("Models") })
                            NavigationBarItem(tab == 2, { tab = 2 }, { Text("⑂") }, label = { Text("State Lab") })
                            NavigationBarItem(tab == 3, { tab = 3 }, { Text("∑") }, label = { Text("Tensor Lab") })
                        }
                    }
                ) { insets ->
                    Box(Modifier.fillMaxSize().padding(insets).consumeWindowInsets(insets)) {
                        when (tab) {
                            0 -> Handwriting()
                            1 -> Models(this@PlaygroundActivity.lifecycle)
                            2 -> StateLab(this@PlaygroundActivity.lifecycle)
                            else -> TensorLab()
                        }
                    }
                }
            }
        }
    }
}

private suspend fun infer(context: Context, values: FloatArray): FloatArray =
    withContext(Dispatchers.IO) {
        val file = File.createTempFile("relu", ".onnx.textproto", context.cacheDir)
        try {
            context.assets.open("relu.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            // No suspensions between open and release. The session stays on its owner thread.
            Session.open(file.absolutePath).use { session ->
                val x = Tensor.floats(longArrayOf(1, 4), values)
                session.run(mapOf("X" to x), listOf("Y")).getValue("Y").toFloatArray()
            }
        } finally {
            file.delete()
        }
    }

@Composable
private fun TensorLab() {
    val context = LocalContext.current.applicationContext
    val input = remember { mutableStateListOf(-1f, 0f, 2f, 3f) }
    var running by remember { mutableStateOf(true) }
    var output by remember { mutableStateOf<String?>(null) }
    var failure by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(running) {
        if (!running) return@LaunchedEffect
        output = null
        failure = null
        try {
            output = infer(context, input.toFloatArray()).joinToString("    ")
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
            Text("$label    ${value.toInt()}")
            Slider(
                value = value,
                onValueChange = { input[i] = it.roundToInt().toFloat(); output = null },
                modifier = Modifier.semantics { contentDescription = label },
                valueRange = -10f..10f, steps = 19, enabled = !running
            )
        }
        Button(onClick = { running = true }, enabled = !running) {
            Text(if (running) "Running…" else "Run on device")
        }
        output?.let { Text("Output Y\n$it", style = MaterialTheme.typography.titleLarge) }
        failure?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    }
}
