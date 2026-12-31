package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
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

private fun ImageProxy.orientedFrame(): Bitmap {
    val frame = toBitmap()
    val transform = Matrix().apply { postRotate(imageInfo.rotationDegrees.toFloat()) }
    val result = Bitmap.createBitmap(frame, 0, 0, frame.width, frame.height, transform, false)
    if (frame !== result) frame.recycle()
    return result
}

/** Keep one prepared classification workflow alive for the capture. */
internal suspend fun Context.liveCamera(owner: LifecycleOwner, model: File, host: ConcurrencyLimiter,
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
                withClassifier(model, host) { classifier ->
                    while (true) {
                        val bitmap = withTimeoutOrNull(10000) {
                            val frame = frames.receive()
                            try { frame.orientedFrame() } finally { frame.close() }
                        } ?: error("Camera timed out. Try again or choose a photo.")
                        ensureActive()
                        val (preview, prediction) = try { classifier.predict(bitmap) } finally { bitmap.recycle() }
                        withContext(Dispatchers.Main.immediate) { show(preview, prediction) }
                        delay(250)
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
