package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.TokenRendering
import java.util.concurrent.Executors
import android.content.Context
import android.os.SystemClock.elapsedRealtimeNanos
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import kotlinx.coroutines.*

internal class Stories(context: Context) {
    companion object {
        private const val promptLimit = 64
        private const val generationLimit = 32
        const val maxRows = promptLimit + generationLimit - 1
    }

    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 16_000_000)

    val model = context.pin("tiny.json")
    val tokenizer = context.pin("tiny_tokenizer.json")

    suspend fun generate(root: File, host: ai.nxrt.ConcurrencyLimiter, prompt: String, update: (String) -> Unit): StreamTiming {
        val start = elapsedRealtimeNanos()
        val timing = StreamTiming()
        require(prompt.isNotBlank() && prompt.toByteArray().size <= 1024) { "Enter 1–1024 bytes of text." }
        Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
            withContext(worker) {
                Stage.withModel("tiny", model.open(root), 16_000_000, host, tokenizer.open(root) to "text.json") { packageModel ->
                    val decoder = packageModel.prepareTensors()
                    var first = true
                    decoder.tokens(prompt, "generate", promptLimit, generationLimit,
                        outputBytes = 1 shl 20, rendering = TokenRendering.WITH_PROMPT).collect { step ->
                        ensureActive()
                        if (first && step.elapsedNs > 0) timing.prefillRate = step.consumed / (step.elapsedNs / 1e9)
                        first = false
                        timing.cacheSummary = "Retained KV · ${step.consumed} rows · ${step.feedbackBytes} B"
                        timing.record((elapsedRealtimeNanos() - start) / 1e9, step.changed)
                        if (!step.stopped) withContext(Dispatchers.Main.immediate) { update(checkNotNull(step.text)) }
                    }
                }
            }
        }
        return timing
    }
}

@Composable
internal fun StoryLab(stories: Stories, root: File, lifecycle: Lifecycle, idle: Boolean,
                      prompt: String, updatePrompt: (String) -> Unit, start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    var timing by remember { mutableStateOf<StreamTiming?>(null) }
    var story by remember { mutableStateOf("") }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                story = ""
                timing = null
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    if (!stories.tokenizer.file(root).isFile) {
        Text("Missing tokenizer. Remove this entry and choose Download TinyStories.")
        return
    }
    Text("TinyStories · CPU · up to 32 new tokens")
    OutlinedTextField(prompt, { updatePrompt(it); story = ""; timing = null }, label = { Text("Story prompt") }, enabled = idle)
    Button({
        val input = prompt
        start {
            story = ""
            timing = null
            timing = stories.generate(root, host, input) { story = it }
        }
    }, enabled = idle) { Text("Generate story") }
    if (story.isNotEmpty()) Text(story)
    timing?.let { Text(it.summary()) }
}
