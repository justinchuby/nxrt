package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Tensor
import android.content.Context
import android.graphics.*
import android.media.ExifInterface
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.activity.result.contract.ActivityResultContracts.RequestPermission
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.size
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.findViewTreeLifecycleOwner
import androidx.lifecycle.withResumed
import androidx.lifecycle.LifecycleEventObserver
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import kotlin.math.exp
import kotlinx.coroutines.*

internal const val edge = 224
private const val area = edge * edge

// Read the picker stream once. Bounds, orientation and pixels must come from the same bytes.
private class EncodedPhoto : ByteArrayOutputStream() {
    fun crop(edge: Int, fit: Boolean): Bitmap {
        val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(buf, 0, count, opts)
        require(opts.outWidth > 0 && opts.outHeight > 0 && opts.outWidth.toLong() * opts.outHeight <= 50_000_000) {
            "Choose a readable image up to 50 megapixels."
        }
        opts.inJustDecodeBounds = false
        opts.inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
        opts.inSampleSize = 1
        while (maxOf(opts.outWidth, opts.outHeight) > 1536 * opts.inSampleSize) opts.inSampleSize *= 2
        val orientation = ExifInterface(ByteArrayInputStream(buf, 0, count))
            .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        val image = requireNotNull(BitmapFactory.decodeByteArray(buf, 0, count, opts)) { "Cannot decode image." }
        val scale = edge.toFloat() / (if (fit) maxOf(image.width, image.height) else minOf(image.width, image.height))
        val transform = Matrix().apply {
            setTranslate(-image.width / 2f, -image.height / 2f)
            when (orientation) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> postScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> postScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> { postRotate(90f); postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> { postRotate(270f); postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(270f)
            }
            postScale(scale, scale)
            postTranslate(edge / 2f, edge / 2f)
        }
        return Bitmap.createBitmap(edge, edge, Bitmap.Config.ARGB_8888).also {
            val canvas = Canvas(it)
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(image, transform, Paint(Paint.FILTER_BITMAP_FLAG))
            image.recycle()
        }
    }
}

internal suspend fun Context.photo(uri: Uri?, size: Int = edge, fit: Boolean = false): Bitmap {
    val data = EncodedPhoto()
    val input = if (uri == null) assets.open("chelsea.png") else requireNotNull(contentResolver.openInputStream(uri))
    input.use {
        val buffer = ByteArray(65536)
        while (true) {
            currentCoroutineContext().ensureActive()
            val n = it.read(buffer)
            if (n < 0) break
            require(data.size() + n <= 32 * 1024 * 1024) { "Choose a photo up to 32 MiB." }
            data.write(buffer, 0, n)
        }
    }
    return data.crop(size, fit)
}

internal fun Bitmap.input(): Tensor {
    val rgb = IntArray(area)
    getPixels(rgb, 0, edge, 0, 0, edge, edge)
    val pixels = ByteArray(3 * area)
    for ((i, pixel) in rgb.withIndex()) {
        pixels[i * 3] = Color.red(pixel).toByte()
        pixels[i * 3 + 1] = Color.green(pixel).toByte()
        pixels[i * 3 + 2] = Color.blue(pixel).toByte()
    }
    return Tensor(2, longArrayOf(1, 224, 224, 3), pixels)
}

internal data class Prediction(val labels: String, val subject: String)

internal inline fun <T> Context.withNormalizer(host: ai.nxrt.HostAdmission, block: (Stage) -> T): T {
    val graph = File.createTempFile("mobilenet_input", ".onnx.textproto", cacheDir)
    return try {
        assets.open("mobilenet_input.onnx.textproto").use { src -> graph.outputStream().use { src.copyTo(it) } }
        Stage.open("normalize", graph.absolutePath, admission = host).use(block)
    } finally {
        graph.delete()
    }
}

internal suspend fun Context.normalized(bitmap: Bitmap, host: ai.nxrt.HostAdmission): Tensor {
    val inputs = withNormalizer(host) { it.run(mapOf("rgb" to bitmap.input()), listOf("input")) }
    currentCoroutineContext().ensureActive()
    return inputs.getValue("input")
}

private suspend fun Context.classify(bitmap: Bitmap, model: File, host: ai.nxrt.HostAdmission): Prediction {
    val inputs = mapOf("input" to normalized(bitmap, host))
    val scores = Stage.open("mobilenet", model.absolutePath, maxLoadBytes = 16_000_000, admission = host).use {
        it.run(inputs, listOf("output")).getValue("output").toFloatArray()
    }
    val labels = assets.open("synset.txt").bufferedReader().use { it.readLines() }
    return predictScores(scores, labels)
}

internal fun predictScores(scores: FloatArray, labels: List<String>): Prediction {
    require(scores.size == 1000 && labels.size == scores.size && scores.all { it.isFinite() }) {
        "Expected 1,000 finite MobileNetV2 scores and matching labels."
    }
    val best = scores.max().toDouble()
    val weights = scores.map { exp(it - best) }
    val total = weights.sum()
    val top = weights.indices.sortedByDescending { weights[it] }.take(3)
    fun name(i: Int) = labels[i].substringAfter(' ').substringBefore(',')
    val summary = top.joinToString("\n") {
        String.format(Locale.ROOT, "%s · %.1f%%", name(it), 100 * weights[it] / total)
    }
    return Prediction(summary, name(top.first()))
}

@Composable
internal fun PhotoLab(pin: HubArtifact, root: File, lifecycle: Lifecycle, idle: Boolean,
                      openStory: ((String) -> Unit)?, start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    var result by remember { mutableStateOf<Pair<Bitmap, Prediction>?>(null) }
    val host = LocalAdmission.current
    fun predict(uri: Uri?) {
        start {
            result = null
            result = withContext(Dispatchers.IO) {
                val bitmap = context.photo(uri)
                ensureActive()
                bitmap to context.classify(bitmap, pin.open(root), host)
            }
        }
    }
    val owner = checkNotNull(LocalView.current.findViewTreeLifecycleOwner())
    var cameraJob by remember { mutableStateOf<Job?>(null) }
    var denied by remember { mutableStateOf(false) }
    var count by remember { mutableIntStateOf(0) }
    val permission = rememberLauncherForActivityResult(RequestPermission()) { allowed ->
        denied = !allowed
        if (allowed && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) start {
            result = null
            count = 0
            cameraJob = currentCoroutineContext().job
            try {
                // Permission results can arrive before the activity resumes.
                lifecycle.withResumed { Unit }
                val model = withContext(Dispatchers.IO) { pin.open(root) }
                context.liveCamera(owner, model, host) { frame, prediction ->
                    result = frame to prediction
                    count++
                }
            } finally {
                cameraJob = null
                result = null
            }
        }
    }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) cameraJob?.cancel()
            if (event == Lifecycle.Event.ON_STOP) result = null
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            cameraJob?.cancel()
        }
    }
    val picker = rememberLauncherForActivityResult(PickVisualMedia()) { uri -> if (uri != null) predict(uri) }
    Text("Classify a photo · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Only the center square is classified. Photos stay on this device.")
    Button({ predict(null) }, enabled = idle) { Text("Try sample photo") }
    OutlinedButton({ picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, enabled = idle) {
        Text("Choose photo")
    }
    if (cameraJob == null) {
        OutlinedButton({ permission.launch(android.Manifest.permission.CAMERA) }, enabled = idle) {
            Text("Start live camera")
        }
    } else {
        Button({ cameraJob?.cancel() }) { Text("Stop camera") }
        Text("Live camera · Classified frames $count")
    }
    if (denied) Text("Camera permission denied. Allow camera access in Settings or choose a photo.")
    result?.let { (preview, prediction) ->
        Text(prediction.labels)
        if (cameraJob != null) {
            Text("Frames stay on this device and are discarded when you stop.")
        } else if (openStory != null) {
            Button({ openStory("Once upon a time, there was a ${prediction.subject}") }, enabled = idle) {
                Text("Use top label in story")
            }
        } else {
            Text("Install TinyStories first to write a story from the top label.")
        }
        Image(preview.asImageBitmap(), "Center crop", Modifier.size(224.dp))
    }
}

private const val maskEdge = 320
private data class Segmentation(val photo: Bitmap, val mask: Bitmap, val overlay: Bitmap, val percent: Int)

private suspend fun segment(photo: Bitmap, model: File, host: ai.nxrt.HostAdmission): Segmentation {
    val count = maskEdge * maskEdge
    val pixels = IntArray(count)
    photo.getPixels(pixels, 0, maskEdge, 0, 0, maskEdge, maskEdge)
    val peak = pixels.maxOf { maxOf(Color.red(it), Color.green(it), Color.blue(it)) }.coerceAtLeast(1).toFloat()
    val input = FloatArray(3 * count)
    pixels.forEachIndexed { i, p ->
        input[i] = (Color.red(p) / peak - .485f) / .229f
        input[count + i] = (Color.green(p) / peak - .456f) / .224f
        input[count * 2 + i] = (Color.blue(p) / peak - .406f) / .225f
    }
    currentCoroutineContext().ensureActive()
    val tensor = Tensor.floats(longArrayOf(1, 3, 320, 320), input)
    val output = Stage.open("u2netp", model.absolutePath, maxLoadBytes = 5_000_000, admission = host).use {
        it.run(mapOf("image" to tensor), listOf("mask")).getValue("mask")
    }
    currentCoroutineContext().ensureActive()
    val scores = output.toFloatArray()
    require(output.shape.contentEquals(longArrayOf(1, 1, 320, 320)) && scores.size == count &&
        scores.all { it in 0f..1f }) { "Expected a finite 320 × 320 foreground mask." }
    val mask = IntArray(count)
    var selected = 0
    scores.forEachIndexed { i, score ->
        val value = (score * 255).toInt()
        mask[i] = Color.rgb(value, value, value)
        if (score >= .5f) {
            selected++
            val p = pixels[i]
            pixels[i] = Color.rgb(Color.red(p) / 2, (Color.green(p) + 230) / 2, (Color.blue(p) + 210) / 2)
        }
    }
    fun bitmap(data: IntArray) = Bitmap.createBitmap(data, maskEdge, maskEdge, Bitmap.Config.ARGB_8888)
    return Segmentation(photo, bitmap(mask), bitmap(pixels), selected * 100 / count)
}

@Composable
internal fun SegmentLab(pin: HubArtifact, root: File, lifecycle: Lifecycle, idle: Boolean,
                        start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    var result by remember { mutableStateOf<Segmentation?>(null) }
    var mode by remember { mutableIntStateOf(0) }
    fun run(uri: Uri?) = start {
        result = null
        mode = 0
        val prediction = withContext(Dispatchers.IO) {
            segment(context.photo(uri, maskEdge, fit = true), pin.open(root), host)
        }
        if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) result = prediction
    }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) result = null }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val picker = rememberLauncherForActivityResult(PickVisualMedia()) { if (it != null) run(it) }
    Text("Foreground segmentation · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Highlight the main subject in teal. The entire photo stays on this device.")
    Button({ run(null) }, enabled = idle) { Text("Segment sample") }
    OutlinedButton({ picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, enabled = idle) {
        Text("Choose photo to segment")
    }
    result?.let {
        Text("Foreground · ${it.percent}% of padded frame")
        val labels = listOf("Overlay", "Mask", "Original")
        Image(listOf(it.overlay, it.mask, it.photo)[mode].asImageBitmap(), labels[mode], Modifier.size(280.dp))
        TextButton({ mode = (mode + 1) % 3 }) { Text("Show ${labels[(mode + 1) % 3].lowercase(Locale.ROOT)}") }
    }
}

// Park–Miller followed by Box–Muller. The same seed is replayable across both apps.
private fun kolamInput(seed: Int): Tensor {
    var state = seed.toLong()
    fun uniform(): Double {
        state = state * 48271 % 2147483647
        return state / 2147483647.0
    }
    return Tensor.floats(longArrayOf(1, 100), FloatArray(100) {
        (Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())).toFloat()
    })
}

private data class Pattern(val image: Bitmap, val summary: String)

private suspend fun generatePattern(seed: Int, model: File, host: ai.nxrt.HostAdmission): Pattern {
    val output = Stage.open("kolam", model.absolutePath, maxLoadBytes = 3_000_000, admission = host).use {
        it.run(mapOf("noise" to kolamInput(seed)), listOf("picture")).getValue("picture")
    }
    currentCoroutineContext().ensureActive()
    val values = output.toFloatArray()
    require(output.shape.contentEquals(longArrayOf(1, 64, 64)) && values.size == 4096 &&
        values.all { it in -0.001f..1.001f }) { "Expected a 64 × 64 grayscale image." }
    val pixels = IntArray(4096) {
        val gray = (values[it] * 255).toInt().coerceIn(0, 255)
        Color.rgb(gray, gray, gray)
    }
    return Pattern(Bitmap.createBitmap(pixels, 64, 64, Bitmap.Config.ARGB_8888),
        "Seed $seed · ${values.count { it > .5f }} bright pixels")
}

@Composable
internal fun KolamLab(pin: HubArtifact, root: File, idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    var seed by remember { mutableIntStateOf(0) }
    var result by remember { mutableStateOf<Pattern?>(null) }
    fun draw(next: Int) = start {
        result = withContext(Dispatchers.IO) { generatePattern(next, pin.open(root), host) }
        seed = next
    }
    Text("Image generation · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Generate a 64 × 64 dot-grid pattern from noise. Replay a seed to compare devices.")
    Button({ draw(seed % 9999 + 1) }, enabled = idle) { Text(if (seed == 0) "Generate pattern" else "Next pattern") }
    result?.let {
        Text(it.summary)
        Image(it.image.asImageBitmap(), "Generated kolam", Modifier.size(256.dp),
            filterQuality = androidx.compose.ui.graphics.FilterQuality.None)
        OutlinedButton({ draw(if (seed == 1) 9999 else seed - 1) }, enabled = idle) { Text("Previous pattern") }
    }
}
