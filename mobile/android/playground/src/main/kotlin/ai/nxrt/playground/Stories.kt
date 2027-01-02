package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Model
import ai.nxrt.ModelStore
import ai.nxrt.TokenRendering
import android.content.Context
import android.os.SystemClock.elapsedRealtimeNanos
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import kotlinx.coroutines.*

internal class Stories(context: Context) {
    // The final sampled token never needs to be fed back into the decoder.
    class Plan(val choice: Model.GenerationChoice) {
        val output = minOf(32L, choice.maxRows).toInt()
        val prompt = (choice.maxRows - output + 1).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    }

    private suspend fun <T> withChoices(root: File, host: ai.nxrt.ConcurrencyLimiter,
                                     body: suspend (Model, List<Model.GenerationChoice>) -> T): T = withContext(Dispatchers.IO) {
        Stage.withModel("tiny", model.open(root), 16_000_000, host, tokenizer.open(root) to "text.json") { owner ->
            val choices = owner.generationChoices.filterNot { it.chat }
            check(choices.isNotEmpty()) { "No raw completion interface available." }
            body(owner, choices)
        }
    }

    suspend fun inspect(root: File, host: ai.nxrt.ConcurrencyLimiter) =
        ModelStore.withLease(root) { withChoices(root, host) { _, choices -> choices } }

    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 16_000_000)

    val model = context.pin("tiny.json")
    val tokenizer = context.pin("tiny_tokenizer.json")

    suspend fun generate(root: File, host: ai.nxrt.ConcurrencyLimiter, prompt: String,
                         choice: Model.GenerationChoice, update: (String) -> Unit): StreamTiming {
        val start = elapsedRealtimeNanos()
        val timing = StreamTiming()
        require(prompt.isNotBlank() && prompt.toByteArray().size <= 1024) { "Enter 1–1024 bytes of text." }
        withChoices(root, host) { owner, choices ->
            check(choice in choices) { "Generation interface changed. Reopen the model." }
            val plan = Plan(choice)
            val stream = owner.prepareTensors(entry = plan.choice.program).tokens(prompt, plan.choice.name,
                plan.prompt, plan.output, outputBytes = 1 shl 20, rendering = TokenRendering.WITH_PROMPT)
            timing.consume(stream, start, host, update)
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
    var choices by remember(root) { mutableStateOf(emptyList<Model.GenerationChoice>()) }
    var error by remember(root) { mutableStateOf<String?>(null) }
    LaunchedEffect(root) {
        try {
            choices = stories.inspect(root, host)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            error = e.message ?: "Cannot inspect generation."
        }
    }
    val first = choices.firstOrNull() ?: run { Text(error ?: "Checking generation…"); return }
    var selected by remember(root, choices) { mutableStateOf(first) }
    val limits = Stories.Plan(selected)
    if (choices.size > 1) {
        Text("Generation interface")
        for (choice in choices) {
            TextButton({
                selected = choice
                story = ""
                timing = null
            }, enabled = idle && choice != selected) {
                Text(if (choice == selected) "✓ ${choice.name}" else choice.name)
            }
        }
    }
    Text("Story limit · ${limits.choice.maxRows} rows")
    Text("TinyStories · up to ${limits.output} new tokens")
    OutlinedTextField(prompt, { updatePrompt(it); story = ""; timing = null }, label = { Text("Story prompt") }, enabled = idle)
    Button({
        val input = prompt
        start {
            story = ""
            timing = null
            timing = stories.generate(root, host, input, limits.choice) { story = it }
        }
    }, enabled = idle) { Text("Generate story") }
    if (story.isNotEmpty()) Text(story)
    timing?.let { Text(it.summary()) }
}
