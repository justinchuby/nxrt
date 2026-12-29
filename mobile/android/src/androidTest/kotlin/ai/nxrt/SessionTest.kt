package ai.nxrt

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SessionTest {
    @Test
    fun runsOnDevice() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val model = File(instrumentation.targetContext.cacheDir, "relu🍏.onnx.textproto")
        try {
            instrumentation.context.assets.open("relu.onnx.textproto").use { stream ->
                model.outputStream().use { stream.copyTo(it) }
            }
            smoke(model.absolutePath)
        } finally {
            model.delete()
        }
    }
}
