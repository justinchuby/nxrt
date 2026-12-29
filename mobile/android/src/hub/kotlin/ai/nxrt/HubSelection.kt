package ai.nxrt

import android.util.JsonReader
import android.util.JsonToken
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/** Ordered pins from one immutable snapshot. Publish descriptor alongside the verified files. */
class HubSelection(entrypoint: HubArtifact, companions: List<HubArtifact> = emptyList(), maxBytes: Long) {
    val files: List<HubArtifact>
    val bytes: Long
    val descriptor: String

    init {
        require(companions.size < 64 && maxBytes > 0) { "Select at most 64 files with a positive model limit." }
        files = java.util.Collections.unmodifiableList(listOf(entrypoint) + companions)
        val first = JSONObject(entrypoint.descriptor)
        val names = mutableSetOf<String>()
        var total = 0L
        for (file in files) {
            val pin = JSONObject(file.descriptor)
            require(pin.getString("repository") == first.getString("repository") &&
                pin.getString("revision") == first.getString("revision")) {
                "Mixed Hub snapshots. Select all files from the same repository and commit."
            }
            require(names.add(pin.getString("filename"))) { "Duplicate Hub path. Select each file once." }
            require(file.bytes <= maxBytes - total) { "Selection exceeds the model limit. Choose fewer files." }
            total += file.bytes
        }
        bytes = total
        descriptor = if (files.size == 1) entrypoint.descriptor else JSONArray(files.map { it.descriptor }).toString()
        require(descriptor.encodeToByteArray().size <= descriptorLimit) { "Hub selection exceeds 4 MiB. Choose fewer files." }
    }

    /** Recheck every digest offline before exposing any of the selected paths. */
    fun open(directory: File): List<File> = files.map { it.open(directory) }

    companion object {
        const val descriptorLimit = 4 * 1024 * 1024

        fun restore(descriptor: String, maxBytes: Long): HubSelection {
            require(descriptor.length <= descriptorLimit && descriptor.encodeToByteArray().size <= descriptorLimit) {
                "Oversized Hub selection. Reinstall this model."
            }
            if (!descriptor.trimStart().startsWith("[")) {
                return HubSelection(HubArtifact(descriptor, maxBytes), maxBytes = maxBytes)
            }
            val files = mutableListOf<HubArtifact>()
            JsonReader(descriptor.reader()).use { reader ->
                reader.beginArray()
                while (reader.hasNext()) {
                    require(files.size < 64 && reader.peek() == JsonToken.STRING) {
                        "Expected at most 64 Hub pins. Reinstall this model."
                    }
                    files.add(HubArtifact(reader.nextString(), maxBytes))
                }
                reader.endArray()
                require(files.size >= 2 && reader.peek() == JsonToken.END_DOCUMENT) {
                    "Incomplete or trailing Hub selection data. Reinstall this model."
                }
            }
            return HubSelection(files.first(), files.drop(1), maxBytes)
        }
    }
}
