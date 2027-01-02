package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubSelection
import ai.nxrt.Model
import kotlin.time.Duration.Companion.nanoseconds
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
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*

// Count audio advanced, never the overlapping lookahead or synthetic drain.
internal class CaptionTiming(private val hop: Duration) {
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
        return "Compute RTF ${"%.3f".format(ratio)} · $steps steps\n$slow over ${hop.inWholeMilliseconds} ms · slowest $peak ms"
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

internal suspend fun <T> Context.withTransducer(files: List<File>, host: ConcurrencyLimiter,
                                                 body: suspend (Model) -> T): T = withContext(Dispatchers.IO) {
    val names = listOf("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
    require(files.size >= names.size) { "Install the complete caption package." }
    val folder = Stage.assemble("starlingEncoder/transducer.json", files.zip(names))
    try {
        assets.open("starling_features.onnx.textproto").use {
            java.nio.file.Files.copy(it, folder.resolve("features.onnx.textproto").toPath())
        }
        Model.withInspected(folder.absolutePath, 300_000_000, host, block = body)
    } finally {
        folder.deleteRecursively()
    }
}

internal sealed interface CaptionPlan {
    data class Nano(val selection: HubSelection, val root: File) : CaptionPlan
    data class Starling(val selection: HubSelection, val root: File) : CaptionPlan
    class Segmented(val open: () -> File, val entry: String, val limit: Long) : CaptionPlan
    class Installed(val open: () -> File, val entry: String, val limit: Long) : CaptionPlan
}

internal fun Model.TransducerCapability.supportsCaptions() =
    sampleRate == 16000 && window in 1..32000 && flush in 0..32000 && hop > 0

private suspend fun Context.captions(model: Model, entry: String?, samples: List<File?>?,
                                    stop: Deferred<Unit>, ready: () -> Unit, update: (String, String) -> Unit) {
    val profile = model.descriptors.filter { entry == null || it.entry == entry }
        .mapNotNull { it.transducer }.singleOrNull()
    require(profile != null && profile.supportsCaptions()) {
        "Select one 16 kHz transducer with window and flush up to 32000 samples."
    }
    val recognizer = model.prepareTransducer(entry)
    val timing = CaptionTiming((profile.hop.toDouble() / profile.sampleRate).seconds)
    var text = ""
    val source = if (samples != null) flow {
        withContext(Dispatchers.Main.immediate) { ready() }
        val clock = TimeSource.Monotonic.markNow()
        var sent = 0
        samples@ for (file in samples) {
            val audio = waveform(null, file).toFloatArray()
            val pcm = if (file == null) audio else audio + FloatArray(32000)
            for (start in pcm.indices step 1600) {
                if (stop.isCompleted) break@samples
                val end = minOf(start + 1600, pcm.size)
                sent += end - start
                delay(sent / 16L - clock.elapsedNow().inWholeMilliseconds)
                emit(pcm.copyOfRange(start, end))
            }
        }
    } else microphone(stop, ready, ::captureBlocks).captionQueue()
    recognizer.steps(source, 16000, 32000, lineBreakAfter = 30).collect { step ->
        text = (text + step.delta).takeLast(1600)
        if (!step.flushing) timing.record(step.elapsedNs.nanoseconds)
        if (!step.flushing || step.delta.isNotEmpty()) {
            val summary = timing.summary()
            withContext(Dispatchers.Main.immediate) { update(text, summary) }
        }
    }
}

@Composable
internal fun CaptionLab(plan: CaptionPlan, lifecycle: Lifecycle, idle: Boolean,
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
                    status = if (sample) "Streaming sample…" else "Listening…"
                }
                val update = { value: String, summary: String -> text = value; metrics = summary }
                when (plan) {
                    is CaptionPlan.Nano -> context.cohereCaptions(plan.selection, plan.root, host, sample, finish,
                        { stamps = it }, ready, update)
                    is CaptionPlan.Starling -> {
                        val files = withContext(Dispatchers.IO) { plan.selection.open(plan.root) }
                        context.withTransducer(files, host) { model ->
                            context.captions(model, null, if (sample) files.drop(4) else null, finish, ready, update)
                        }
                    }
                    is CaptionPlan.Segmented -> {
                        val file = withContext(Dispatchers.IO) { plan.open() }
                        val pcm = if (sample) withContext(Dispatchers.IO) { context.waveform(null).toFloatArray() } else null
                        context.utteranceCaptions(file, plan.entry, plan.limit, host, pcm, finish, { stamps = it }, ready, update)
                    }
                    is CaptionPlan.Installed -> {
                        val path = withContext(Dispatchers.IO) { plan.open().absolutePath }
                        Model.withInspected(path, plan.limit, host) { model ->
                            context.captions(model, plan.entry, if (sample) listOf(null) else null, finish, ready, update)
                        }
                    }
                }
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
    Text(when (plan) {
        is CaptionPlan.Nano -> "Continuous captions · Cohere Transcribe 2 Nano"
        is CaptionPlan.Starling -> "Continuous captions · Starling"
        is CaptionPlan.Installed, is CaptionPlan.Segmented -> "Continuous captions"
    }, style = MaterialTheme.typography.titleMedium)
    if (job == null) {
        Text(when (plan) {
            is CaptionPlan.Nano -> "Auto-detects 14 languages. Drafts refresh as you speak and finalize after a pause or 15 seconds. Sample downloads three WAVs on first use (license unspecified)."
            is CaptionPlan.Starling -> "Chinese, English, Japanese, Arabic, Indonesian, Russian, Thai and Vietnamese. Keeps listening through pauses. Recent text stays in memory."
            is CaptionPlan.Segmented -> "Drafts update while you speak. A pause or the package clip limit finalizes the text."
            is CaptionPlan.Installed -> "Streams 16 kHz audio and retains recent text in memory. Finish to process the remaining samples."
        })
        Button({ begin(true) }, enabled = idle) {
            Text(if (plan is CaptionPlan.Installed || plan is CaptionPlan.Segmented) "Stream sample" else "Stream three languages")
        }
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
