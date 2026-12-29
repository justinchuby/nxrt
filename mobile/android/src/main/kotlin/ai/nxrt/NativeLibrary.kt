package ai.nxrt

/** Android loaded the app, but the NXRT shared library could not be linked. */
class NxrtLibraryException internal constructor(cause: UnsatisfiedLinkError) :
    IllegalStateException(
        "Cannot load libnxrt_jni.so for process architecture ${System.getProperty("os.arch")}. " +
            "Use an arm64-v8a device or emulator and include the matching ABI split. " +
            "Check that the APK contains lib/arm64-v8a/libnxrt_jni.so and its dependencies.",
        cause
    )

// Keep linking out of JVM class initializers. Cache success only, so callers
// still get the linker cause after a failed attempt or a split installation.
private val linked by lazy {
    try {
        System.loadLibrary("nxrt_jni")
    } catch (error: UnsatisfiedLinkError) {
        throw NxrtLibraryException(error)
    }
}

internal fun <T> nativeBinding(api: T): T {
    linked
    return api
}
