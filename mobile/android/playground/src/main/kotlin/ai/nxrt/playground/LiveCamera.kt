package ai.nxrt.playground

import ai.nxrt.HostAdmission
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.Observer
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel

private fun ImageProxy.cropFrame(): Bitmap {
    val frame = toBitmap()
    try {
        val scale = edge.toFloat() / minOf(frame.width, frame.height)
        val transform = Matrix().apply {
            setTranslate(-frame.width / 2f, -frame.height / 2f)
            postRotate(imageInfo.rotationDegrees.toFloat())
            postScale(scale, scale)
            postTranslate(edge / 2f, edge / 2f)
        }
        return Bitmap.createBitmap(edge, edge, Bitmap.Config.ARGB_8888).also {
            Canvas(it).drawBitmap(frame, transform, Paint(Paint.FILTER_BITMAP_FLAG))
        }
    } finally {
        frame.recycle()
    }
}

/** Keep both thread-confined sessions alive for one foreground capture. */
internal suspend fun Context.liveCamera(owner: LifecycleOwner, model: File, host: HostAdmission,
                                        show: (Bitmap, Prediction) -> Unit) {
    val provider = withContext(Dispatchers.IO) {
        ProcessCameraProvider.getInstance(this@liveCamera).get(10, TimeUnit.SECONDS)
    }
    val selector = CameraSelector.DEFAULT_BACK_CAMERA
    check(provider.hasCamera(selector)) { "No rear camera. Choose a photo instead." }
    val resolution = ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)
    val analysis = ImageAnalysis.Builder()
        .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(resolution).build())
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .build()
    // No queue. Release rejected frames immediately, including during cancellation.
    val frames = Channel<ImageProxy>(Channel.RENDEZVOUS, onUndeliveredElement = { it.close() })
    analysis.setAnalyzer(ContextCompat.getMainExecutor(this)) {
        if (frames.trySend(it).isFailure) it.close()
    }
    val errors = Observer<CameraState> { state ->
        if (state.error != null) frames.close(IllegalStateException("Camera unavailable. Close other camera apps or choose a photo."))
    }
    var camera: androidx.camera.core.Camera? = null
    try {
        camera = provider.bindToLifecycle(owner, selector, analysis)
        camera.cameraInfo.cameraState.observe(owner, errors)
        Executors.newSingleThreadExecutor().asCoroutineDispatcher().use { worker ->
            withContext(worker) {
                val labels = assets.open("synset.txt").bufferedReader().use { it.readLines() }
                withNormalizer(host) { normalizer ->
                    Stage.withModel("mobilenet", model, maxLoadBytes = 16_000_000, admission = host) { owner ->
                        val classifier = owner.prepareClassifier()
                        while (true) {
                            val bitmap = withTimeoutOrNull(10000) {
                                val frame = frames.receive()
                                try { frame.cropFrame() } finally { frame.close() }
                            } ?: error("Camera timed out. Try again or choose a photo.")
                            ensureActive()
                            val input = normalizer.run(mapOf("rgb" to bitmap.input()), listOf("input"))
                            ensureActive()
                            val scores = classifier.classify(input.getValue("input"))
                            val prediction = predictScores(scores, labels)
                            withContext(Dispatchers.Main.immediate) { show(bitmap, prediction) }
                            delay(250)
                        }
                    }
                }
            }
        }
    } finally {
        frames.cancel()
        analysis.clearAnalyzer()
        camera?.cameraInfo?.cameraState?.removeObserver(errors)
        provider.unbind(analysis)
    }
}
