package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.ModelSignature
import ai.nxrt.inputPayloadChange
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

    // Only this pinned demo knows which tensor inputs carry KV and their axes.
    fun cacheEstimate(signature: ModelSignature, from: Int, to: Int): String {
        val unknown = "KV payload estimate unavailable"
        val cache = signature.inputs.filter { it.name.startsWith("past_key_values.") }
        if (cache.isEmpty()) return unknown
        val begin = mutableMapOf<Long, Long>()
        val end = mutableMapOf<Long, Long>()
        for (port in cache) {
            val shape = port.shape ?: return unknown
            if (shape.size != 4 || shape[2] >= 0 || shape[2] == shape[0] || (shape[0] != 1L && shape[0] >= 0)) return unknown
            if (shape[0] < 0) {
                begin[shape[0]] = 1
                end[shape[0]] = 1
            }
            begin[shape[2]] = from.toLong()
            end[shape[2]] = to.toLong()
        }
        val change = signature.inputPayloadChange(cache.map { it.name }.toSet(), begin, end)
        val bytes = change.after.inputBytes ?: return unknown
        val growth = change.deltaBytes ?: return unknown
        return "KV estimate · $to rows · $bytes B (+$growth B since $from rows) · excludes workspace"
    }

    private fun ids(values: LongArray) = Tensor.longs(longArrayOf(1, values.size.toLong()), values)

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
                require(next.size in 1..promptLimit) { "Enter 1–64 prompt tokens." }
                val promptRows = next.size
                val sequence = next.toMutableList()
                ensureActive()
                Session.open(path.absolutePath, maxLoadBytes = 16_000_000, admission = host).use { session ->
                    val ports = session.signature()
                    val names = ports.outputs.map { it.name }
                    var past = emptyMap<String, Tensor>()
                    var offset = 0
                    var previous = codec.decode(sequence.toLongArray(), skipSpecialTokens = true)
                    for (step in 0 until generationLimit) {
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
                        if (id == 50256 || step == generationLimit - 1) {
                            val bytes = past.filterKeys { it.startsWith("present.") }.values.sumOf { it.data.size.toLong() }
                            timing.cacheSummary = cacheEstimate(ports, promptRows, offset + next.size) +
                                "\nReturned KV · $bytes B"
                        }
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
