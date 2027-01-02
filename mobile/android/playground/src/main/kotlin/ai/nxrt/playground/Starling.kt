package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubSelection
import ai.nxrt.Model
import ai.nxrt.resampledPCM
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

internal suspend fun <T> Context.withTransducer(files: List<Pair<File, String>>, host: ConcurrencyLimiter,
                                                 body: suspend (Model) -> T): T {
    return withBundled("starlingEncoder/transducer", files, 300_000_000, host, body)
}

internal class CaptionPlan(
    val title: String,
    val help: String,
    val sampleLabel: String,
    private val entry: String?,
    private val sampleAudio: suspend Context.() -> List<File?>,
    private val withModel: suspend Context.(ConcurrencyLimiter, suspend (Model) -> Unit) -> Unit,
) {
    suspend fun run(context: Context, host: ConcurrencyLimiter, sample: Boolean, finish: Deferred<Unit>,
                    timeline: (String) -> Unit, ready: () -> Unit, update: (String, String) -> Unit) {
        val audio = if (sample) withContext(Dispatchers.IO) { context.sampleAudio() } else null
        context.withModel(host) { model ->
            context.captions(model, entry, audio, finish, timeline, ready, update)
        }
    }

    companion object {
        fun installed(open: () -> File, entry: String, limit: Long, segmented: Boolean) = CaptionPlan(
            "Continuous captions",
            if (segmented) "Drafts update while you speak. A pause or the package clip limit finalizes the text."
            else "Streams audio and retains recent text in memory. Finish to process the remaining samples.",
            "Stream sample", entry, { listOf(null) },
        ) { host, body ->
            val path = withContext(Dispatchers.IO) { open().absolutePath }
            Model.withInspected(path, limit, host) { body(it) }
        }

        fun starling(selection: HubSelection, root: File) = CaptionPlan(
            "Continuous captions · Starling",
            "Chinese, English, Japanese, Arabic, Indonesian, Russian, Thai and Vietnamese. Keeps listening through pauses. Recent text stays in memory.",
            "Stream three languages", null,
            { CatalogFiles("starlingEncoder", selection).samples.map { it.open(root) } },
        ) { host, body ->
            val files = withContext(Dispatchers.IO) { CatalogFiles("starlingEncoder", selection).open(root) }
            withTransducer(files, host, body)
        }
    }
}

internal fun Model.TransducerCapability.supportsCaptions() =
    sampleRate in 8000..192000 && window in 1..32000 && flush in 0..32000 && hop > 0

internal suspend fun Context.captions(model: Model, entry: String?, samples: List<File?>?,
                                      stop: Deferred<Unit>, timeline: (String) -> Unit,
                                      ready: () -> Unit, update: (String, String) -> Unit) {
    val binding = requireNotNull(model.captionInterface(entry)) {
        "Select one available live caption interface."
    }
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
    } else microphone(stop, ready, ::captureBlocks).captionQueue(if (binding.utterances != null) 80 else 20)
    val policy = binding.utterances
    if (policy != null) {
        return utteranceCaptions(model, binding.entry, source.resampledPCM(captureRate, policy.sampleRate),
            policy.sampleRate, timeline, update)
    }
    val profile = binding.transducer
    require(profile != null && profile.supportsCaptions()) {
        "Select an 8–192 kHz transducer with window and flush up to 32000 samples."
    }
    val recognizer = model.prepareTransducer(binding.entry)
    val timing = CaptionTiming((profile.hop.toDouble() / profile.sampleRate).seconds)
    var text = ""
    recognizer.steps(source.resampledPCM(captureRate, profile.sampleRate), profile.sampleRate, 32000, lineBreakAfter = 30).collect { step ->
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
                plan.run(context, host, sample, finish, { stamps = it }, ready, update)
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
    Text(plan.title, style = MaterialTheme.typography.titleMedium)
    if (job == null) {
        Text(plan.help)
        Button({ begin(true) }, enabled = idle) {
            Text(plan.sampleLabel)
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
