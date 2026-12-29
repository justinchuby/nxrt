package ai.nxrt.playground

import java.io.File
import java.io.IOException
import org.json.JSONArray
import org.json.JSONObject

/** Process-wide checkpoints outside native timing. A missing counter is unknown. */
internal data class ProcessMemory(val residentBytes: Long?, val lifetimePeakResidentBytes: Long?) {
    companion object {
        private val counter = Regex("""(VmRSS|VmHWM):\s+(\d+)\s+kB\s*""")

        fun parse(lines: Sequence<String>): ProcessMemory {
            var rss: Long? = null
            var peak: Long? = null
            for (line in lines) {
                val match = counter.matchEntire(line) ?: continue
                val kib = match.groupValues[2].toLongOrNull() ?: continue
                if (kib !in 1..(Long.MAX_VALUE / 1024)) continue
                if (match.groupValues[1] == "VmRSS") rss = kib * 1024 else peak = kib * 1024
                if (rss != null && peak != null) break
            }
            return ProcessMemory(rss, peak)
        }

        fun read(): ProcessMemory = try {
            File("/proc/self/status").useLines { parse(it) }
        } catch (_: IOException) {
            ProcessMemory(null, null)
        } catch (_: SecurityException) {
            ProcessMemory(null, null)
        }
    }

    fun json() = JSONObject().put("residentBytes", residentBytes)
        .put("lifetimePeakResidentBytes", lifetimePeakResidentBytes)
}

internal class RunMemory(val beforeLoad: ProcessMemory, val afterLoad: ProcessMemory,
                         val afterRuns: List<ProcessMemory>) {
    fun json() = JSONObject().put("beforeLoad", beforeLoad.json()).put("afterLoad", afterLoad.json())
        .put("afterRuns", JSONArray(afterRuns.map { it.json() }))

    fun summary(): String {
        fun size(bytes: Long?) = bytes?.let { "$it B" } ?: "unavailable"
        val largest = afterRuns.mapNotNull { it.residentBytes }.maxOrNull()
        return "Process RSS · before ${size(beforeLoad.residentBytes)} · loaded ${size(afterLoad.residentBytes)}" +
            "\nLargest post-run RSS · ${size(largest)}" +
            "\nProcess lifetime peak RSS · ${size(beforeLoad.lifetimePeakResidentBytes)} → " +
            size(afterRuns.lastOrNull()?.lifetimePeakResidentBytes)
    }
}
