package ai.nxrt.consumer

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubFileLink
import ai.nxrt.NxrtLibraryException
import ai.nxrt.PackagePreview
import ai.nxrt.Session
import ai.nxrt.StateOwner
import ai.nxrt.Tokenizer
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle

/** This minified APK deliberately omits the shared library from the full AAR. */
class Check : Instrumentation() {
    override fun onCreate(arguments: Bundle?) = start()

    override fun onStart() {
        val result = Bundle()
        val code = try {
            repeat(2) {
                unavailable { Session.runtimeVersion }
                unavailable { ConcurrencyLimiter(1).close() }
                unavailable { StateOwner.kvCache(1).close() }
                unavailable { HubFileLink.parse("https://huggingface.co/demo/test/blob/main/model.onnx") }
                unavailable { Tokenizer(byteArrayOf()).close() }
                unavailable { PackagePreview.fromTail(byteArrayOf(0), 1L) }
            }
            result.putString("nxrt", "missing-library-handled")
            Activity.RESULT_OK
        } catch (failure: Throwable) {
            result.putString("failure", failure.stackTraceToString())
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }

    private fun unavailable(call: () -> Unit) {
        val error = runCatching(call).exceptionOrNull()
        check(error is NxrtLibraryException && error.cause is UnsatisfiedLinkError) {
            "Expected a recoverable native loader failure, got $error"
        }
        check("lib/arm64-v8a/libnxrt_jni.so" in error.message.orEmpty())
    }
}
