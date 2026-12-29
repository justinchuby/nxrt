package ai.nxrt

import java.io.File
import java.io.InputStream

/** A selected file, independent of discovery, publication, leases and eviction. */
interface ModelSource {
    /** Display label only. Never use as a path or storage key. */
    val filename: String

    /** Blocking. Return a complete file in the caller's private directory.
     * Enforce limits during transfer. Throw from checkCancelled to stop.
     * Progress reports received and optional expected bytes on this worker. */
    fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit = { _, _ -> },
              checkCancelled: () -> Unit = {}): File
}

/** Keep optional resumable partials private and on the installation volume. */
data class StagingPolicy(val maxBytes: Long, val availableBytes: Long? = null, val partials: File? = null) {
    init {
        require(maxBytes > 0 && (availableBytes == null || availableBytes >= 0)) {
            "Provide a positive model limit and a nonnegative free space estimate in bytes."
        }
    }
}

/** Supply a fresh stream per attempt, for example from ContentResolver or AssetManager. */
class LocalFileSource(override val filename: String, private val open: () -> InputStream) : ModelSource {
    constructor(file: File) : this(file.name, { file.inputStream() })

    override fun stage(directory: File, policy: StagingPolicy, progress: (Long, Long?) -> Unit,
                       checkCancelled: () -> Unit): File {
        checkCancelled()
        val cap = minOf(policy.maxBytes, policy.availableBytes ?: Long.MAX_VALUE)
        val target = File.createTempFile("model-", ".part", directory)
        var complete = false
        try {
            var total = 0L
            open().use { input ->
                target.outputStream().use { output ->
                    val buffer = ByteArray(65536)
                    while (true) {
                        checkCancelled()
                        val count = input.read(buffer)
                        if (count < 0) break
                        check(count > 0) { "Model stream stalled. Reopen the selected file and retry." }
                        require(count <= cap - total) {
                            "Import exceeds $cap bytes. Check available space and the model limit."
                        }
                        output.write(buffer, 0, count)
                        total += count
                        progress(total, null)
                    }
                }
            }
            checkCancelled()
            require(total > 0) { "Empty file. Choose a complete model." }
            complete = true
            return target
        } finally {
            if (!complete) target.delete()
        }
    }
}
