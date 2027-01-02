package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.PromptImage
import ai.nxrt.CaptionUpdate
import androidx.compose.ui.draw.scale
import ai.nxrt.ModelStore
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color as Ink
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.window.Dialog
import kotlinx.coroutines.channels.Channel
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
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.findViewTreeLifecycleOwner
import androidx.lifecycle.withResumed
import androidx.lifecycle.LifecycleEventObserver
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import ai.nxrt.ClassificationModel
import ai.nxrt.Model
import kotlinx.coroutines.*

// Read the picker stream once. Bounds, orientation and pixels must come from the same bytes.
private class EncodedPhoto : ByteArrayOutputStream() {
    fun decode(crop: MediaInput.RGB?): Bitmap {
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
        val swap = orientation in ExifInterface.ORIENTATION_TRANSPOSE..ExifInterface.ORIENTATION_ROTATE_270
        val sourceWidth = if (swap) image.height else image.width
        val sourceHeight = if (swap) image.width else image.height
        val width = crop?.width ?: sourceWidth
        val height = crop?.height ?: sourceHeight
        val scale = maxOf(width.toFloat() / sourceWidth, height.toFloat() / sourceHeight)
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
            postTranslate(width / 2f, height / 2f)
        }
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also {
            val canvas = Canvas(it)
            canvas.drawColor(Color.BLACK)
            canvas.drawBitmap(image, transform, Paint(Paint.FILTER_BITMAP_FLAG))
            image.recycle()
        }
    }
}

internal suspend fun Context.photo(uri: Uri?, crop: MediaInput.RGB? = MediaInput.RGB(224, 224)): Bitmap {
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
    return data.decode(crop)
}

internal fun Bitmap.input(): Tensor {
    val rgb = IntArray(width * height)
    getPixels(rgb, 0, width, 0, 0, width, height)
    val pixels = ByteArray(3 * rgb.size)
    for ((i, pixel) in rgb.withIndex()) {
        pixels[i * 3] = Color.red(pixel).toByte()
        pixels[i * 3 + 1] = Color.green(pixel).toByte()
        pixels[i * 3 + 2] = Color.blue(pixel).toByte()
    }
    return Tensor(2, longArrayOf(1, height.toLong(), width.toLong(), 3), pixels)
}

internal data class Prediction(val labels: String, val subject: String?)

internal suspend fun <T> Context.withNormalizer(host: ai.nxrt.ConcurrencyLimiter, block: (ai.nxrt.TensorModel) -> T): T {
    val graph = File.createTempFile("mobilenet_input", ".onnx.textproto", cacheDir)
    return try {
        assets.open("mobilenet_input.onnx.textproto").use { src -> graph.outputStream().use { src.copyTo(it) } }
        Stage.withModel("normalize", graph, admission = host) { block(it.prepareTensors()) }
    } finally {
        graph.delete()
    }
}

internal suspend fun Context.normalized(bitmap: Bitmap, host: ai.nxrt.ConcurrencyLimiter): Tensor {
    val inputs = withNormalizer(host) { it.run(mapOf("rgb" to bitmap.input()), listOf("input")) }
    currentCoroutineContext().ensureActive()
    return inputs.getValue("input")
}

private fun Tensor.bitmap(): Bitmap {
    require(dtype == 2 && shape.size == 4 && shape[0] == 1L && shape[3] == 3L &&
        shape[1] in 1L..4096L && shape[2] in 1L..4096L && shape[1] * shape[2] * 3 == data.size.toLong()) {
        "Expected an RGB canvas up to 4096 pixels per side."
    }
    val width = shape[2].toInt()
    val height = shape[1].toInt()
    fun channel(index: Int) = data[index].toInt() and 255
    val pixels = IntArray(width * height) { i ->
        Color.rgb(channel(3 * i), channel(3 * i + 1), channel(3 * i + 2))
    }
    return Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888)
}

internal sealed interface VisionSource {
    class Catalog(val pin: HubArtifact, val root: File) : VisionSource
    class Package(val open: () -> File, val entry: String?, val limit: Long) : VisionSource
}

internal suspend fun <T> Context.withClassifier(source: VisionSource, host: ai.nxrt.ConcurrencyLimiter,
                                                run: suspend (ClassificationModel) -> T): T = withContext(Dispatchers.IO) {
    when (source) {
        is VisionSource.Catalog -> withClassifier(source.pin.open(source.root), host, run)
        is VisionSource.Package -> Model.withInspected(source.open().absolutePath, source.limit, host) {
            run(it.prepareClassifier(source.entry))
        }
    }
}

internal suspend fun <T> Context.withClassifier(graph: File, host: ai.nxrt.ConcurrencyLimiter,
                                                run: suspend (ClassificationModel) -> T): T =
    withBundled("mobilenet/rgb", listOf(graph to "model.onnx"), 16_000_000, host) {
        run(it.prepareClassifier())
    }

internal fun ClassificationModel.predict(bitmap: Bitmap): Pair<Bitmap, Prediction> {
    val result = classifyImage(bitmap.input())
    val summary = result.ranking.indices.take(3).mapIndexed { position, id ->
        val name = result.labels.getOrNull(position) ?: "Class $id"
        String.format(Locale.ROOT, "%s · %.1f%%", name, 100 * result.ranking.probabilities[position])
    }.joinToString("\n")
    return result.canvas.bitmap() to Prediction(summary, result.labels.firstOrNull())
}

@Composable
internal fun PhotoLab(source: VisionSource, lifecycle: Lifecycle, idle: Boolean,
                      openStory: ((String) -> Unit)?, start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    var result by remember { mutableStateOf<Pair<Bitmap, Prediction>?>(null) }
    val host = LocalAdmission.current
    fun predict(uri: Uri?) {
        start {
            result = null
            result = withContext(Dispatchers.IO) {
                val bitmap = context.photo(uri, crop = null)
                ensureActive()
                context.withClassifier(source, host) { it.predict(bitmap) }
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
                context.liveCamera(owner, source, host) { frame, prediction ->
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
    Text("The workflow sets the image crop and scale. Photos stay on this device.")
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
        Text(prediction.labels, Modifier.testTag("photoLabels"))
        if (cameraJob != null) {
            Text("Frames stay on this device and are discarded when you stop.")
        } else if (prediction.subject == null) {
            Text("This model provides class IDs without labels.")
        } else {
            if (openStory != null) {
                Button({ openStory("Once upon a time, there was a ${prediction.subject}") }, enabled = idle) {
                    Text("Use top label in story")
                }
            }
            KeepText(prediction.subject, idle)
        }
        Image(preview.asImageBitmap(), "Center crop", Modifier.size(224.dp))
    }
}

internal data class RegionLabel(val label: String, val color: Int, val count: Int)
internal data class Segmentation(val photo: Bitmap, val mask: Bitmap, val overlay: Bitmap, val percent: Int,
                                 val legend: List<RegionLabel> = emptyList())

internal fun renderSemantic(photo: Bitmap, classes: Tensor, capability: Model.SemanticCapability): Segmentation {
    val ids = classes.toLongArray()
    require(classes.shape.contentEquals(longArrayOf(1, photo.height.toLong(), photo.width.toLong())) &&
        ids.size == photo.width * photo.height) { "Expected one class per source pixel." }
    val palette = IntArray(capability.labels.size) { id ->
        // An odd stride permutes the 24-bit RGB space. Keep both previews identical.
        Color.BLACK or ((0x28c3dc + id * 0x9e3779) and 0xffffff)
    }
    val counts = IntArray(palette.size)
    val pixels = IntArray(ids.size)
    photo.getPixels(pixels, 0, photo.width, 0, 0, photo.width, photo.height)
    val mask = IntArray(ids.size) { Color.BLACK }
    var labeled = 0
    ids.forEachIndexed { i, id ->
        if (id != capability.ignoreIndex) {
            require(id >= 0 && id < palette.size) { "Unknown semantic class." }
            val color = palette[id.toInt()]
            counts[id.toInt()]++
            labeled++
            val p = pixels[i]
            mask[i] = color
            pixels[i] = Color.rgb((Color.red(p) + Color.red(color)) / 2, (Color.green(p) + Color.green(color)) / 2,
                (Color.blue(p) + Color.blue(color)) / 2)
        }
    }
    val legend = counts.indices.filter { counts[it] > 0 }.map {
        RegionLabel(capability.labels[it], palette[it], counts[it])
    }.sortedByDescending { it.count }
    fun bitmap(data: IntArray) = Bitmap.createBitmap(data, photo.width, photo.height, Bitmap.Config.ARGB_8888)
    return Segmentation(photo, bitmap(mask), bitmap(pixels), labeled * 100 / ids.size, legend)
}

internal suspend fun segment(source: Bitmap, model: VisionSource, host: ai.nxrt.ConcurrencyLimiter): Segmentation {
    currentCoroutineContext().ensureActive()
    val output = when (model) {
        is VisionSource.Catalog -> Stage.withModel("u2netp", model.pin.open(model.root),
            maxLoadBytes = 5_000_000, admission = host) { it.prepareForeground().segmentAligned(source.input()) }
        is VisionSource.Package -> Model.withInspected(model.open().absolutePath, model.limit, host) {
            it.prepareForeground(model.entry).segmentAligned(source.input())
        }
    }
    currentCoroutineContext().ensureActive()
    val photo = output.canvas.bitmap()
    val scores = output.mask.toFloatArray()
    val count = scores.size
    require(count == photo.width * photo.height && scores.all { it in 0f..1f }) {
        "Expected one foreground probability per pixel."
    }
    val pixels = IntArray(count)
    photo.getPixels(pixels, 0, photo.width, 0, 0, photo.width, photo.height)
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
    fun bitmap(data: IntArray) = Bitmap.createBitmap(data, photo.width, photo.height, Bitmap.Config.ARGB_8888)
    return Segmentation(photo, bitmap(mask), bitmap(pixels), selected * 100 / count)
}

@Composable
internal fun SegmentLab(source: VisionSource, lifecycle: Lifecycle, idle: Boolean, semantic: Boolean = false,
                        start: (suspend () -> Unit) -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    var result by remember { mutableStateOf<Segmentation?>(null) }
    var mode by remember { mutableIntStateOf(0) }
    fun run(uri: Uri?) = start {
        result = null
        mode = 0
        val prediction = withContext(Dispatchers.IO) {
            val photo = context.photo(uri, crop = null)
            if (semantic) {
                require(source is VisionSource.Package)
                Model.withInspected(source.open().absolutePath, source.limit, host) {
                    val model = it.prepareSemanticSegmentation(source.entry)
                    val classes = model.segment(photo.input())
                    currentCoroutineContext().ensureActive()
                    renderSemantic(photo, classes, model.capability)
                }
            } else segment(photo, source, host)
        }
        if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) result = prediction
    }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) result = null }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val picker = rememberLauncherForActivityResult(PickVisualMedia()) { if (it != null) run(it) }
    Text(if (semantic) "Semantic segmentation · CPU" else "Foreground segmentation · CPU", style = MaterialTheme.typography.titleMedium)
    Text(if (semantic) "Color regions by class. Ignored pixels stay unchanged in the overlay." else "Highlight the main subject in teal. The entire photo stays on this device.")
    Button({ run(null) }, enabled = idle) { Text("Segment sample") }
    OutlinedButton({ picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, enabled = idle) {
        Text("Choose photo to segment")
    }
    result?.let {
        if (semantic) {
            Text("Labeled · ${it.percent}% of source · ${it.legend.size} classes")
            it.legend.take(12).forEach { region ->
                androidx.compose.foundation.layout.Row {
                    Text("●  ", color = androidx.compose.ui.graphics.Color(region.color))
                    Text("${region.label} · ${region.count} px")
                }
            }
            if (it.legend.size > 12) Text("Showing the 12 largest classes.")
        } else Text("Foreground · ${it.percent}% of model canvas")
        val labels = listOf("Overlay", "Mask", "Original")
        Image(listOf(it.overlay, it.mask, it.photo)[mode].asImageBitmap(), labels[mode], Modifier.size(280.dp))
        TextButton({ mode = (mode + 1) % 3 }) { Text("Show ${labels[(mode + 1) % 3].lowercase(Locale.ROOT)}") }
    }
}

private data class Pattern(val image: Bitmap, val bright: Int)
private data class SamplePreview(val seed: Long, val summary: String, val picture: Pattern?)

internal fun grayscaleValues(output: Tensor): FloatArray? {
    val shape = output.shape
    if (output.dtype != 1 || !(shape.size == 2 || shape.size == 3 && shape[0] == 1L)) return null
    val width = shape.last()
    val height = shape[shape.size - 2]
    if (width !in 1L..4096 || height !in 1L..4096 || width * height > 1_000_000 ||
        width * height * 4 != output.data.size.toLong()) return null
    val values = output.toFloatArray()
    return values.takeIf { samples -> samples.all { it in -0.001f..1.001f } }
}

private fun grayscale(output: Tensor): Pattern? {
    val values = grayscaleValues(output) ?: return null
    val width = output.shape.last().toInt()
    val height = values.size / width
    val pixels = IntArray(values.size) {
        val gray = (values[it] * 255).toInt().coerceIn(0, 255)
        Color.rgb(gray, gray, gray)
    }
    return Pattern(Bitmap.createBitmap(pixels, width, height, Bitmap.Config.ARGB_8888),
        values.count { it > .5f })
}

@Composable
internal fun KolamLab(pin: HubArtifact, root: File, idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    Text("Image generation · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Generate a dot-grid pattern from noise. Replay a seed to compare devices.")
    SamplingLab(null, idle, { seed ->
        withContext(Dispatchers.IO) {
            Stage.withModel("kolam", pin.open(root), maxLoadBytes = 3_000_000, admission = host) {
                it.prepareSeededNormal().sample(seed)
            }
        }
    }, start)
}

@Composable
internal fun SamplingLab(capability: Model.SeededNormalCapability?, idle: Boolean, sample: suspend (Long) -> Tensor,
                         start: (suspend () -> Unit) -> Unit) {
    val seeds = Model.SeededNormalCapability.validSeeds
    var input by remember { mutableStateOf("1") }
    var result by remember { mutableStateOf<SamplePreview?>(null) }
    var showImage by remember { mutableStateOf(false) }
    fun draw(seed: Long) = start {
        val output = sample(seed)
        result = withContext(Dispatchers.Default) {
            val text = EditorType.from(output.dtype)?.preview(output.data) ?: "${output.data.size} bytes"
            val picture = grayscale(output)
            require(capability != null || picture != null) { "Expected a grayscale image." }
            SamplePreview(seed, "Seed $seed · ${output.shape.contentToString()} · $text", picture)
        }
        input = seed.toString()
    }
    if (capability != null) {
        Text("Noise · ${capability.noise.dtype} → Sample · ${capability.sample.dtype}", style = MaterialTheme.typography.bodySmall)
        OutlinedTextField(input, { input = it }, Modifier.testTag("sampleSeed"), enabled = idle,
            singleLine = true, label = { Text("Seed") })
        Text("Enter a seed from 1 to ${seeds.last}.", style = MaterialTheme.typography.bodySmall)
        val seed = input.toLongOrNull()
        Button({ seed?.let { draw(it) } }, enabled = idle && seed != null && seed in seeds) { Text("Run sampler") }
    } else if (result == null) {
        Button({ draw(1) }, enabled = idle) { Text("Generate pattern") }
    }
    result?.let { preview ->
        val picture = preview.picture
        if (capability != null) {
            Text(preview.summary, Modifier.testTag("samplePreview"), style = MaterialTheme.typography.bodySmall)
            if (picture != null) {
                TextButton({ showImage = !showImage }) { Text(if (showImage) "Hide grayscale" else "View as grayscale") }
            }
        }
        if (picture != null && (capability == null || showImage)) {
            Text("Seed ${preview.seed} · ${picture.bright} bright pixels")
            Image(picture.image.asImageBitmap(), "Generated grayscale image", Modifier.size(256.dp),
                filterQuality = androidx.compose.ui.graphics.FilterQuality.None)
        }
        Button({ draw(if (preview.seed == seeds.last) 1 else preview.seed + 1) }, enabled = idle) {
            Text(if (capability == null) "Next pattern" else "Next seed")
        }
        OutlinedButton({ draw(if (preview.seed == 1L) seeds.last else preview.seed - 1) }, enabled = idle) {
            Text(if (capability == null) "Previous pattern" else "Previous seed")
        }
    }
}

internal data class PromptDraft(val points: List<PromptImage.Point> = emptyList(), val corner: Offset? = null,
                                val box: PromptImage.Box? = null) {
    val role get() = if (box == null) "points" else if (points.isEmpty()) "box" else "points_box"

    fun mark(p: Offset, tool: String): PromptDraft {
        if (p.x !in 0f..1f || p.y !in 0f..1f) return this
        if (tool != "Box") return copy(points = points + PromptImage.Point(p.x, p.y, tool == "Include"))
        if (corner == null) return copy(corner = p, box = null)
        if (p.x == corner.x || p.y == corner.y) return this
        return copy(corner = null, box = PromptImage.Box(minOf(p.x, corner.x), minOf(p.y, corner.y),
            maxOf(p.x, corner.x), maxOf(p.y, corner.y)))
    }

    fun ready(capability: Model.PromptableCapability, edit: String): Boolean {
        if (edit !in capability.edits || corner != null || (box == null && points.isEmpty())) return false
        val n = capability.pointCounts[edit] as? Model.Dimension.Fixed
        return n == null || n.size == points.size.toLong()
    }
}

@Composable
internal fun PromptLab(root: File, source: VisionSource.Package, capability: Model.PromptableCapability,
                       lifecycle: Lifecycle, idle: Boolean) {
    var photo by remember { mutableStateOf<Uri?>(null) }
    var showing by remember { mutableStateOf(false) }
    val picker = rememberLauncherForActivityResult(PickVisualMedia()) {
        if (it != null) { photo = it; showing = true }
    }
    Button({ photo = null; showing = true }, enabled = idle) { Text("Mark sample photo") }
    OutlinedButton({ picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, enabled = idle) {
        Text("Choose photo to mark")
    }
    if (showing) {
        DisposableEffect(lifecycle) {
            val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) showing = false }
            lifecycle.addObserver(observer)
            onDispose { lifecycle.removeObserver(observer) }
        }
        Dialog(onDismissRequest = { showing = false }) {
            Surface(shape = MaterialTheme.shapes.large) {
                PromptEditor(root, source, capability, photo) { showing = false }
            }
        }
    }
}

private fun overlayPrompt(photo: Bitmap, mask: Tensor): Bitmap {
    val scores = mask.toFloatArray()
    require(scores.size == photo.width * photo.height) { "Mask and source sizes differ." }
    val pixels = IntArray(scores.size)
    photo.getPixels(pixels, 0, photo.width, 0, 0, photo.width, photo.height)
    scores.forEachIndexed { i, score ->
        if (score >= .5f) {
            val p = pixels[i]
            pixels[i] = Color.rgb(Color.red(p) / 2, (Color.green(p) + 230) / 2, (Color.blue(p) + 210) / 2)
        }
    }
    return Bitmap.createBitmap(pixels, photo.width, photo.height, Bitmap.Config.ARGB_8888)
}

@Composable
private fun PromptEditor(root: File, source: VisionSource.Package, capability: Model.PromptableCapability,
                         uri: Uri?, dismiss: () -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    val commands = remember { Channel<Pair<PromptDraft, Boolean>>(1) }
    var preview by remember { mutableStateOf<Bitmap?>(null) }
    var draft by remember { mutableStateOf(PromptDraft()) }
    var tool by remember { mutableStateOf(if ("points" in capability.edits) "Include" else "Box") }
    var busy by remember { mutableStateOf(true) }
    var applied by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(root, source.entry, uri) {
        try {
            withContext(Dispatchers.IO) {
                val photo = context.photo(uri, crop = null)
                ModelStore.withLease(root) {
                    Model.withInspected(source.open().absolutePath, source.limit, host) { owner ->
                        val model = owner.preparePromptableSegmentation(source.entry)
                        var current = model.encode(photo.input())
                        withContext(Dispatchers.Main) { preview = photo; busy = false }
                        for ((request, refine) in commands) {
                            try {
                                current = current.edit(request.points, request.box, refine)
                                val image = overlayPrompt(photo, checkNotNull(current.mask))
                                withContext(Dispatchers.Main) {
                                    preview = image
                                    applied = true
                                    draft = PromptDraft()
                                    busy = false
                                }
                            } catch (e: CancellationException) { throw e }
                            catch (e: Exception) { withContext(Dispatchers.Main) { message = e.message; busy = false } }
                        }
                    }
                }
            }
        } catch (e: CancellationException) { throw e }
        catch (e: Exception) { message = e.message; busy = false }
    }
    fun submit(refine: Boolean) {
        if (commands.trySend(draft to refine).isSuccess) { busy = true; message = null }
    }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Mark a region", style = MaterialTheme.typography.titleLarge)
        preview?.let { image ->
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                for (name in listOf("Include", "Exclude", "Box")) {
                    val role = if (name == "Box") "box" else "points"
                    if (capability.edits.any { it.contains(role) }) {
                        FilterChip(tool == name, { tool = name }, { Text(name) }, enabled = !busy)
                    }
                }
            }
            Text(if (tool == "Box") "Tap two opposite corners." else "Tap the photo to mark a point.")
            Box(Modifier.fillMaxWidth().aspectRatio(image.width.toFloat() / image.height)) {
                Image(image.asImageBitmap(), "Interactive mask", Modifier.matchParentSize())
                androidx.compose.foundation.Canvas(Modifier.matchParentSize().pointerInput(tool, busy) {
                    if (!busy) detectTapGestures { p ->
                        if (p.x in 0f..size.width.toFloat() && p.y in 0f..size.height.toFloat()) {
                            draft = draft.mark(Offset(p.x / size.width, p.y / size.height), tool)
                        }
                    }
                }) {
                    for (p in draft.points) {
                        val center = Offset(p.x * size.width, p.y * size.height)
                        drawCircle(if (p.include) Ink(0xff047771) else Ink.Red, 9.dp.toPx(), center)
                        val dx = Offset(5.dp.toPx(), 0f)
                        val dy = Offset(0f, 5.dp.toPx())
                        drawLine(Ink.White, center - dx, center + dx, 2.dp.toPx())
                        if (p.include) drawLine(Ink.White, center - dy, center + dy, 2.dp.toPx())
                    }
                    draft.corner?.let { drawCircle(Ink.Yellow, 5.dp.toPx(), Offset(it.x * size.width, it.y * size.height)) }
                    draft.box?.let { b ->
                        drawRect(Ink.Yellow, Offset(b.left * size.width, b.top * size.height),
                            androidx.compose.ui.geometry.Size((b.right - b.left) * size.width, (b.bottom - b.top) * size.height),
                            style = Stroke(2.dp.toPx()))
                    }
                }
            }
            Text("${draft.points.size} points" + if (draft.box != null) " · 1 box" else "")
            val required = capability.pointCounts[draft.role] as? Model.Dimension.Fixed
            when {
                draft.corner != null -> Text("Tap the opposite corner to finish the box.")
                draft.role !in capability.edits -> Text(if (draft.role == "points_box")
                    "Clear marks and use points or a box separately." else "Mark both a box and a point.")
                required != null && required.size != draft.points.size.toLong() ->
                    Text("Apply requires exactly ${required.size} point(s).")
            }
            TextButton({ draft = PromptDraft() }, enabled = !busy) { Text("Clear marks") }
            Row {
                if (draft.role in capability.edits) {
                    Button({ submit(false) }, enabled = !busy && draft.ready(capability, draft.role)) { Text("Apply") }
                }
                val refine = "refine_${draft.role}"
                if (applied && refine in capability.edits) {
                    OutlinedButton({ submit(true) }, enabled = !busy && draft.ready(capability, refine)) { Text("Refine") }
                }
            }
        }
        if (busy) Text(if (preview == null) "Encoding photo…" else "Updating mask…")
        message?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        TextButton(dismiss) { Text("Done") }
    }
}

internal data class LiveSubtitles(val committed: List<String> = emptyList(), val draft: String? = null) {
    fun apply(update: CaptionUpdate): LiveSubtitles = when (update) {
        CaptionUpdate.Idle -> this
        CaptionUpdate.Retract -> copy(draft = null)
        is CaptionUpdate.Draft -> copy(draft = update.text)
        is CaptionUpdate.Commit -> LiveSubtitles(committed.takeLast(2) + update.text)
    }
}

@Composable
internal fun VideoCaptionLab(root: File, source: VisionSource.Package, capability: Model.VideoCaptionCapability,
                        lifecycle: Lifecycle, idle: Boolean) {
    val owner = checkNotNull(LocalView.current.findViewTreeLifecycleOwner())
    var front by remember { mutableStateOf(true) }
    var denied by remember { mutableStateOf(false) }
    var showing by remember { mutableStateOf(false) }
    val permission = rememberLauncherForActivityResult(RequestPermission()) { allowed ->
        denied = !allowed
        showing = allowed && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
    }
    Text("Live captions · ${capability.source} → ${capability.target}", style = MaterialTheme.typography.titleMedium)
    Text("Keep your face, hands and upper body in view. Frames stay on this device.")
    FilterChip(front, { front = !front }, { Text(if (front) "Front camera" else "Rear camera") }, enabled = idle)
    Button({ permission.launch(android.Manifest.permission.CAMERA) }, enabled = idle) { Text("Start live captions") }
    if (denied) Text("Camera permission denied. Allow camera access in Settings to use live captions.")
    if (showing) {
        DisposableEffect(lifecycle) {
            val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_PAUSE) showing = false }
            lifecycle.addObserver(observer)
            onDispose { lifecycle.removeObserver(observer) }
        }
        Dialog(onDismissRequest = { showing = false }) {
            Surface(shape = MaterialTheme.shapes.large) {
                CaptionSession(root, source, owner, front) { showing = false }
            }
        }
    }
}

@Composable
private fun CaptionSession(root: File, source: VisionSource.Package, owner: androidx.lifecycle.LifecycleOwner,
                           front: Boolean, dismiss: () -> Unit) {
    val context = LocalContext.current.applicationContext
    val host = LocalAdmission.current
    var preview by remember { mutableStateOf<Bitmap?>(null) }
    var subtitles by remember { mutableStateOf(LiveSubtitles()) }
    var finishing by remember { mutableStateOf(false) }
    var stopped by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(root, source.entry, front) {
        try {
            owner.lifecycle.withResumed { Unit }
            context.withCameraFrames(owner, front) { next ->
                withContext(Dispatchers.IO) {
                    ModelStore.withLease(root) {
                        Model.withInspected(source.open().absolutePath, source.limit, host) { model ->
                            val caption = model.prepareVideoCaption(source.entry)
                            while (true) {
                                val frame = next()
                                val last = withContext(Dispatchers.Main) {
                                    preview = frame.bitmap
                                    finishing
                                }
                                val update = caption.push(frame.bitmap.input(), frame.captureUs, last)
                                withContext(Dispatchers.Main) { subtitles = subtitles.apply(update) }
                                if (last) break
                            }
                        }
                    }
                }
            }
        } catch (e: CancellationException) { throw e }
        catch (e: Exception) { message = e.message ?: "Cannot run video captions. Reopen the package." }
        finally {
            preview = null
            subtitles = subtitles.apply(CaptionUpdate.Retract)
            stopped = true
        }
    }
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Live captions", style = MaterialTheme.typography.titleLarge)
        if (!stopped && preview == null) Text("Opening camera…")
        preview?.let {
            Image(it.asImageBitmap(), "Live video", Modifier.fillMaxWidth().weight(1f, fill = false)
                .scale(if (front) -1f else 1f, 1f))
        }
        Column(Modifier.heightIn(max = 180.dp).verticalScroll(rememberScrollState())) {
            subtitles.committed.forEach { Text(it, style = MaterialTheme.typography.titleMedium) }
            subtitles.draft?.let { Text(it, color = MaterialTheme.colorScheme.secondary) }
            message?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        }
        Row {
            TextButton(dismiss) { Text(if (stopped) "Done" else "Cancel") }
            if (!stopped) Button({ finishing = true }, enabled = !finishing && preview != null) {
                Text(if (finishing) "Finishing…" else "Finish")
            }
        }
    }
}
