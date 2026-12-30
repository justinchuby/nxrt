package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.HubSelection
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.material3.*
import androidx.compose.ui.Modifier
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.*
import java.io.File
import java.util.concurrent.Executors
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*

// Count audio advanced, never the overlapping lookahead or synthetic drain.
internal class CaptionTiming {
    companion object {
        const val hopSamples = 5120
        private val hop = (hopSamples / 16000.0).seconds
    }
    var steps = 0L
        private set
    var slow = 0L
        private set
    var longest = Duration.ZERO
        private set
    private var total = Duration.ZERO

    fun record(elapsed: Duration) {
        steps++
        total += elapsed
        longest = maxOf(longest, elapsed)
        if (elapsed > hop) slow++
    }

    val factor: Double? get() = if (steps == 0L) null else (total / hop) / steps

    fun summary(): String {
        val ratio = factor ?: return ""
        val peak = Math.round(longest.inWholeNanoseconds / 1e6)
        return "Compute RTF ${"%.3f".format(ratio)} · $steps steps\n$slow over 320 ms · slowest $peak ms"
    }
}

// The pinned encoder advances 32 frames per call and reads 13 more for lookahead.
// Keep the overlap, including the 25 ms analysis window. Never conflate PCM.
internal class CaptionWindows {
    private val pcm = FloatArray(7440)
    private var filled = 120
    private var first = true

    suspend fun push(block: FloatArray, consume: suspend (FloatArray) -> Unit) {
        var offset = 0
        while (offset < block.size) {
            val n = minOf(pcm.size - filled, block.size - offset)
            block.copyInto(pcm, filled, offset, offset + n)
            filled += n
            offset += n
            if (filled == pcm.size) {
                if (first) {
                    for (i in 0 until 120) pcm[i] = pcm[239 - i]
                    first = false
                }
                consume(pcm)
                pcm.copyInto(pcm, 0, CaptionTiming.hopSamples)
                filled -= CaptionTiming.hopSamples
            }
        }
    }
}

private class Starling(private val features: Session, private val encoder: Session,
                       private val decoder: Session, private val joiner: Session, private val tokens: List<String>) {
    private val signature = encoder.signature()
    private val outputs = signature.outputs.map { it.name }
    private val state = signature.inputs.filter { it.name != "x" }.associate { port ->
        val dims = requireNotNull(port.shape).map { if (it < 0) 1L else it }.toLongArray()
        val width = if (port.dtype == 7) 8 else 4
        port.name to Tensor(port.dtype, dims, ByteArray(dims.fold(width) { n, d -> Math.multiplyExact(n, d.toInt()) }))
    }.toMutableMap()

    private var last = 0L
    private fun decode(previous: Long, current: Long) =
        decoder.run(mapOf("y" to Tensor.longs(longArrayOf(1, 2), longArrayOf(previous, current))),
            listOf("decoder_out")).getValue("decoder_out")
    private var prediction = decode(-1, 0)
    private var blanks = 0
    private var text = ""

    suspend fun step(block: FloatArray): String {
        currentCoroutineContext().ensureActive()
        val x = features.run(mapOf("pcm" to Tensor.floats(longArrayOf(7440), block)), listOf("x"))
        val result = encoder.run(state + x, outputs)
        for (key in state.keys) state[key] = result.getValue("new_$key")
        val frames = result.getValue("encoder_out").toFloatArray()
        require(frames.size == 8 * 512) { "Unexpected Starling encoder width. Reinstall the model." }
        for (i in frames.indices step 512) {
            currentCoroutineContext().ensureActive()
            val frame = Tensor.floats(longArrayOf(1, 512), frames.copyOfRange(i, i + 512))
            val scores = joiner.run(mapOf("encoder_out" to frame, "decoder_out" to prediction),
                listOf("logit")).getValue("logit").toFloatArray()
            require(scores.size == tokens.size) { "Starling vocabulary mismatch. Reinstall the model." }
            var best = 0
            for (j in scores.indices) if (scores[j] > scores[best]) best = j
            if (best == 0 || best == 10) {
                if (blanks < 30) blanks++
                continue
            }
            prediction = decode(last, best.toLong())
            last = best.toLong()
            if (best > 10) {
                if (blanks >= 30 && text.isNotBlank()) text += "\n"
                val piece = tokens[best].replace('▁', ' ')
                text = (text + if (text.isEmpty() || text.endsWith('\n')) piece.trimStart() else piece).takeLast(1600)
                blanks = 0
            }
        }
        return text
    }
}

// Normalize short AudioRecord reads so the queue is measured in audio time.
internal fun captureBlocks(read: suspend (FloatArray, Int, Int) -> Int) = flow {
    while (true) {
        val block = FloatArray(1600)
        var filled = 0
        while (filled < block.size) {
            val n = read(block, filled, block.size - filled)
            require(n in 0..block.size - filled) { "Invalid audio block." }
            if (n == 0) {
                if (filled > 0) emit(block.copyOf(filled))
                return@flow
            }
            filled += n
        }
        emit(block)
    }
}

// Never suspend the recorder behind inference. Even a series of short stalls can
// exhaust AudioRecord's own buffer without a single slow send.
internal fun Flow<FloatArray>.captionQueue(capacity: Int = 20) = channelFlow {
    this@captionQueue.collect { block ->
        currentCoroutineContext().ensureActive()
        check(trySend(block).isSuccess) { "Audio input overrun. Close other tasks and retry." }
    }
}.buffer(capacity).flowOn(Dispatchers.IO)

private suspend fun Context.captions(selection: HubSelection, root: File, host: HostAdmission, sample: Boolean,
                                     stop: Deferred<Unit>, ready: () -> Unit, update: (String, String) -> Unit) {
    Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
        withContext(worker) {
            val files = selection.open(root)
            fun open(i: Int) = Session.open(files[i].absolutePath, maxLoadBytes = selection.files[i].bytes, admission = host)
            // Exclude the 16 trailing disambiguation symbols from the joiner vocabulary.
            val tokens = files[3].readLines().take(16000).map { it.substringBeforeLast(' ') }
            withFeatures(host, "starling_features.onnx.textproto") { features ->
                open(0).use { encoder -> open(1).use { decoder -> open(2).use { joiner ->
                    val model = Starling(features, encoder, decoder, joiner, tokens)
                    val windows = CaptionWindows()
                    val timing = CaptionTiming()
                    var previous = ""
                    suspend fun consume(block: FloatArray, flushing: Boolean = false) {
                        val start = TimeSource.Monotonic.markNow()
                        val text = model.step(block)
                        if (!flushing) timing.record(start.elapsedNow())
                        if (!flushing || text != previous) {
                            previous = text
                            val summary = timing.summary()
                            withContext(Dispatchers.Main.immediate) { update(text, summary) }
                        }
                    }
                    if (sample) {
                        withContext(Dispatchers.Main.immediate) { ready() }
                        val clock = TimeSource.Monotonic.markNow()
                        var sent = 0
                        samples@ for (file in files.drop(4)) {
                            val pcm = waveform(null, file).toFloatArray() + FloatArray(32000)
                            for (start in pcm.indices step 1600) {
                                if (stop.isCompleted) break@samples
                                val end = minOf(start + 1600, pcm.size)
                                sent += end - start
                                delay(sent / 16L - clock.elapsedNow().inWholeMilliseconds)
                                windows.push(pcm.copyOfRange(start, end), ::consume)
                            }
                        }
                    } else {
                        microphone(stop, ready, ::captureBlocks).captionQueue().collect {
                            windows.push(it, ::consume)
                        }
                    }
                    windows.push(FloatArray(16000)) { consume(it, flushing = true) }
                } } }
            }
        }
    }
}

@Composable
internal fun CaptionLab(selection: HubSelection, nano: Boolean, root: File, lifecycle: Lifecycle, idle: Boolean,
                         start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    var text by remember { mutableStateOf("") }
    var status by remember { mutableStateOf("") }
    var stamps by remember { mutableStateOf("") }
    var expanded by remember { mutableStateOf(false) }
    var metrics by remember { mutableStateOf("") }
    var stop by remember { mutableStateOf<CompletableDeferred<Unit>?>(null) }
    var job by remember { mutableStateOf<Job?>(null) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) job?.cancel()
            if (event == Lifecycle.Event.ON_STOP) { text = ""; status = ""; metrics = ""; stamps = "" }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); job?.cancel() }
    }
    fun begin(sample: Boolean) {
        start {
            job = currentCoroutineContext().job
            text = ""
            stamps = ""
            expanded = false
            metrics = ""
            status = "Preparing captions…"
            val finish = CompletableDeferred<Unit>()
            try {
                lifecycle.withResumed { Unit }
                val ready = {
                    stop = finish
                    status = if (sample) "Streaming Chinese, English and Japanese…" else "Listening…"
                }
                val update = { value: String, summary: String -> text = value; metrics = summary }
                if (nano) context.cohereCaptions(selection, root, host, sample, finish, { stamps = it }, ready, update)
                else context.captions(selection, root, host, sample, finish, ready, update)
                status = if (text.isBlank()) "No speech detected" else "Captions complete"
            } catch (error: Throwable) {
                metrics = ""
                status = ""
                throw error
            } finally {
                stop = null
                job = null
            }
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) begin(false)
        else status = "Allow microphone access in Settings or stream the sample."
    }
    Text(if (nano) "Continuous captions · Cohere Transcribe 2 Nano" else "Continuous captions · Starling", style = MaterialTheme.typography.titleMedium)
    if (job == null) Text(if (nano) "Auto-detects 14 languages. Drafts refresh as you speak and finalize after a pause or 15 seconds. Sample downloads three WAVs on first use (license unspecified)." else "Chinese, English, Japanese, Arabic, Indonesian, Russian, Thai and Vietnamese. Keeps listening through pauses. Recent text stays in memory.")
    if (job == null) {
        Button({ begin(true) }, enabled = idle) { Text("Stream three languages") }
        OutlinedButton({ permission.launch(android.Manifest.permission.RECORD_AUDIO) }, enabled = idle) {
            Text("Start continuous captions")
        }
    }
    stop?.let { signal ->
        Button({ signal.complete(Unit); stop = null; status = "Finishing…" }) { Text("Finish captions") }
    }
    if (status.isNotEmpty()) Text(status)
    if (metrics.isNotEmpty()) Text(metrics, style = MaterialTheme.typography.bodySmall)
    if (job == null && stamps.isNotEmpty()) {
        TextButton({ expanded = !expanded }) { Text("Word & token timestamps") }
        if (expanded) Text(stamps, style = MaterialTheme.typography.bodySmall)
    }
    if (text.isNotEmpty()) {
        val captions = remember { BringIntoViewRequester() }
        Text(if (job == null) text else text.takeLast(200), modifier = Modifier.bringIntoViewRequester(captions))
        LaunchedEffect(text) {
            if (job != null) {
                withFrameNanos { }
                captions.bringIntoView()
            }
        }
    }
}
