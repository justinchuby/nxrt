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
internal suspend fun Context.liveCamera(owner: LifecycleOwner, model: VisionSource, host: ConcurrencyLimiter,
                                        show: (Bitmap, Prediction) -> Unit) {
    withCameraFrames(owner, front = false) { next ->
        withClassifier(model, host) { classifier ->
            while (true) {
                val bitmap = next().bitmap
                val (preview, prediction) = try {
                    currentCoroutineContext().ensureActive()
                    classifier.predict(bitmap)
                } finally {
                    bitmap.recycle()
                }
                withContext(Dispatchers.Main.immediate) { show(preview, prediction) }
                delay(250)
            }
        }
    }
}

internal data class TimedFrame(val bitmap: Bitmap, val captureUs: Long)

/** Bind on Main. Convert a frame only when the worker asks for one. */
internal suspend fun Context.withCameraFrames(owner: LifecycleOwner, front: Boolean,
                                             consume: suspend (suspend () -> TimedFrame) -> Unit) {
    val provider = withContext(Dispatchers.IO) {
        ProcessCameraProvider.getInstance(this@withCameraFrames).get(10, TimeUnit.SECONDS)
    }
    val selector = if (front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
    check(provider.hasCamera(selector)) { "Selected camera unavailable. Try another camera." }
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
        consume {
            withTimeoutOrNull(10000) {
                val frame = frames.receive()
                try {
                    TimedFrame(frame.orientedFrame(), frame.imageInfo.timestamp / 1000)
                } finally {
                    frame.close()
                }
            } ?: error("Camera timed out. Restart capture.")
        }
    } finally {
        frames.cancel()
        analysis.clearAnalyzer()
        camera?.cameraInfo?.cameraState?.removeObserver(errors)
        provider.unbind(analysis)
    }
}
