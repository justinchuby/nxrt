package ai.nxrt.playground

import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import android.graphics.*
import android.media.ExifInterface
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts.PickVisualMedia
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.size
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Locale
import kotlin.math.exp
import kotlinx.coroutines.*

private const val edge = 224
private const val area = edge * edge

// Read the picker stream once. Bounds, orientation and pixels must come from the same bytes.
private class EncodedPhoto : ByteArrayOutputStream() {
    fun crop(): Bitmap {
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
        val scale = edge.toFloat() / minOf(image.width, image.height)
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

internal suspend fun Context.photo(uri: Uri?): Bitmap {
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
    return data.crop()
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

private data class Prediction(val labels: String, val subject: String)

internal suspend fun Context.normalized(bitmap: Bitmap, host: ai.nxrt.HostAdmission): Tensor {
    val graph = File.createTempFile("mobilenet_input", ".onnx.textproto", cacheDir)
    val inputs = try {
        assets.open("mobilenet_input.onnx.textproto").use { src -> graph.outputStream().use { src.copyTo(it) } }
        Session.open(graph.absolutePath, admission = host).use {
            it.run(mapOf("rgb" to bitmap.input()), listOf("input"))
        }
    } finally {
        graph.delete()
    }
    currentCoroutineContext().ensureActive()
    return inputs.getValue("input")
}

private suspend fun Context.classify(bitmap: Bitmap, model: File, host: ai.nxrt.HostAdmission): Prediction {
    val inputs = mapOf("input" to normalized(bitmap, host))
    val scores = Session.open(model.absolutePath, maxLoadBytes = 16_000_000, admission = host).use {
        it.run(inputs, listOf("output")).getValue("output").toFloatArray()
    }
    val labels = assets.open("synset.txt").bufferedReader().use { it.readLines() }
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
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) result = null }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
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
    val picker = rememberLauncherForActivityResult(PickVisualMedia()) { uri -> if (uri != null) predict(uri) }
    Text("Classify a photo · CPU", style = MaterialTheme.typography.titleMedium)
    Text("Only the center square is classified. Photos stay on this device.")
    Button({ predict(null) }, enabled = idle) { Text("Try sample photo") }
    OutlinedButton({ picker.launch(PickVisualMediaRequest(PickVisualMedia.ImageOnly)) }, enabled = idle) {
        Text("Choose photo")
    }
    result?.let { (preview, prediction) ->
        Text(prediction.labels)
        if (openStory != null) {
            Button({ openStory("Once upon a time, there was a ${prediction.subject}") }, enabled = idle) {
                Text("Use top label in story")
            }
        } else {
            Text("Install TinyStories first to write a story from the top label.")
        }
        Image(preview.asImageBitmap(), "Center crop", Modifier.size(224.dp))
    }
}
