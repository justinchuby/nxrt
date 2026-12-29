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

/** Descriptive statistics over the entire observed series after the first invocation. */
internal class WarmLatency(samples: List<Long>) {
    val count = samples.size - 1
    val medianNanoseconds: Double
    val populationStdDevNanoseconds: Double
    val p95Nanoseconds: Long?

    init {
        require(count > 0) { "Measure at least two runs to summarize warm latency." }
        val warm = samples.drop(1).sorted()
        medianNanoseconds = (warm[(count - 1) / 2].toDouble() + warm[count / 2].toDouble()) / 2
        val mean = warm.average()
        val sum = warm.sumOf {
            val delta = it.toDouble() - mean
            delta * delta
        }
        populationStdDevNanoseconds = kotlin.math.sqrt(sum / count)
        p95Nanoseconds = if (count >= 20) warm[(95 * count - 1) / 100] else null
    }

    fun json() = JSONObject().put("count", count).put("medianNanoseconds", medianNanoseconds)
        .put("populationStdDevNanoseconds", populationStdDevNanoseconds)
        .put("p95Nanoseconds", p95Nanoseconds)
}

/** Elapsed seconds from request start. Generation is capped at 32 or 128 events.
 * Include empty deltas and never retain text or token IDs. */
internal class StreamTiming {
    private val arrivals = mutableListOf<Double>()
    var firstText: Double? = null
        private set
    var prefillRate: Double? = null

    fun record(seconds: Double, hasText: Boolean) {
        arrivals.add(seconds)
        if (hasText && firstText == null) firstText = seconds
    }

    val rate: Double?
        get() {
            if (arrivals.isEmpty()) return null
            val span = arrivals.last() - arrivals.first()
            return if (span > 0) (arrivals.size - 1) / span else null
        }

    fun summary(): String {
        fun ms(seconds: Double?) = seconds?.let { "%.2f ms".format(it * 1000) } ?: "unavailable"
        fun speed(rate: Double?) = rate?.let { "%.1f tok/s".format(it) } ?: "unavailable"
        val lines = mutableListOf(
            "${arrivals.size} token events · includes EOS if emitted",
            "TTFT ${ms(arrivals.firstOrNull())} · first text ${ms(firstText)}",
            "After first ${speed(rate)}"
        )
        prefillRate?.let { lines.add("Prefill run ${speed(it)}") }
        val gaps = arrivals.zipWithNext { a, b -> b - a }.sorted()
        val n = gaps.size
        if (n > 0) {
            val median = (gaps[(n - 1) / 2] + gaps[n / 2]) / 2
            val tail = if (n >= 20) " · p95 ${ms(gaps[(95 * n - 1) / 100])}" else ""
            lines.add("Token gap median ${ms(median)}$tail")
        }
        return lines.joinToString("\n")
    }
}
