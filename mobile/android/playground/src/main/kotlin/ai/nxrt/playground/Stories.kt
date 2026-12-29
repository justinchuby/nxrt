package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import ai.nxrt.Tokenizer
import android.content.Context
import android.os.SystemClock.elapsedRealtimeNanos
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.*

internal class Stories(context: Context) {
    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 16_000_000)

    val model = context.pin("tiny.json")
    val tokenizer = context.pin("tiny_tokenizer.json")

    private fun ids(values: LongArray): Tensor {
        val data = ByteBuffer.allocate(values.size * 8).order(ByteOrder.LITTLE_ENDIAN)
        data.asLongBuffer().put(values)
        return Tensor(7, longArrayOf(1, values.size.toLong()), data.array())
    }

    // Keep every native call, including close, on the same worker.
    suspend fun generate(root: File, host: ai.nxrt.HostAdmission, prompt: String, update: (String) -> Unit) = coroutineScope {
        val ui = this
        val start = elapsedRealtimeNanos()
        val timing = StreamTiming()
        withContext(Dispatchers.IO) {
            require(prompt.isNotBlank() && prompt.toByteArray().size <= 1024) { "Enter 1–1024 bytes of text." }
            val path = model.open(root)
            Tokenizer(tokenizer.open(root).readBytes()).use { codec ->
                var next = codec.encode(prompt)
                require(next.size in 1..64) { "Enter 1–64 prompt tokens." }
                val sequence = next.toMutableList()
                ensureActive()
                Session.open(path.absolutePath, maxLoadBytes = 16_000_000, admission = host).use { session ->
                    val ports = session.signature()
                    val names = ports.outputs.map { it.name }
                    var past = emptyMap<String, Tensor>()
                    var offset = 0
                    var previous = codec.decode(sequence.toLongArray(), skipSpecialTokens = true)
                    for (step in 0 until 32) {
                        ensureActive()
                        val inputs = ports.inputs.associate { port ->
                            port.name to when (port.name) {
                                "input_ids" -> ids(next)
                                "position_ids" -> ids(LongArray(next.size) { (offset + it).toLong() })
                                "attention_mask" -> ids(LongArray(offset + next.size) { 1L })
                                else -> {
                                    check(port.name.startsWith("past_key_values."))
                                    val shape = checkNotNull(port.shape)
                                    if (step == 0) Tensor.floats(longArrayOf(1, shape[1], 0, shape[3]), floatArrayOf())
                                    else past.getValue("present." + port.name.removePrefix("past_key_values."))
                                }
                            }
                        }
                        val runStart = elapsedRealtimeNanos()
                        past = session.run(inputs, names)
                        if (step == 0) {
                            val seconds = (elapsedRealtimeNanos() - runStart) / 1e9
                            if (seconds > 0) timing.prefillRate = next.size / seconds
                        }
                        ensureActive()
                        val logits = past.getValue("logits").toFloatArray()
                        val vocab = 50257
                        check(logits.size == vocab * next.size)
                        val id = (0 until vocab).maxBy { logits[logits.size - vocab + it].also { check(it.isFinite()) } }
                        if (id == 50256) {
                            timing.record((elapsedRealtimeNanos() - start) / 1e9, false)
                            break
                        }
                        offset += next.size
                        next = longArrayOf(id.toLong())
                        sequence.add(id.toLong())
                        val text = codec.decode(sequence.toLongArray(), skipSpecialTokens = true)
                        timing.record((elapsedRealtimeNanos() - start) / 1e9, text != previous)
                        previous = text
                        ui.launch { update(text) }
                    }
                }
            }
        }
        timing
    }
}

@Composable
internal fun StoryLab(stories: Stories, root: File, lifecycle: Lifecycle, idle: Boolean,
                      start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    var prompt by remember { mutableStateOf("Once upon a time") }
    var timing by remember { mutableStateOf<StreamTiming?>(null) }
    var story by remember { mutableStateOf("") }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                story = ""
                prompt = ""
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
    OutlinedTextField(prompt, { prompt = it; story = ""; timing = null }, label = { Text("Story prompt") }, enabled = idle)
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
