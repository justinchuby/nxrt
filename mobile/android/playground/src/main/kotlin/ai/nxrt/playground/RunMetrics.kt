package ai.nxrt.playground

import ai.nxrt.TokenEvent
import android.os.SystemClock.elapsedRealtimeNanos
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext
import ai.nxrt.ExecutionDevice
import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.PlacementPolicy
import ai.nxrt.Session
import ai.nxrt.Tensor
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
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

    private fun size(bytes: Long?) = bytes?.let { "$it B" } ?: "unavailable"

    fun activationSummary(bytes: Long?, planning: Boolean = true): String {
        val estimate = if (planning) bytes?.let { "$it bytes" } ?: "unavailable for this run"
            else "unavailable for partitioned execution"
        return "Activation estimate · $estimate\n" +
            "Excludes weights, persistent state and workspace. RSS covers the whole process.\n" + summary()
    }

    fun workflowSummary(afterClose: ProcessMemory) =
        "Process RSS · before ${size(beforeLoad.residentBytes)} · prepared ${size(afterLoad.residentBytes)}" +
            " · returned ${size(afterRuns.lastOrNull()?.residentBytes)} · closed ${size(afterClose.residentBytes)}" +
            "\nProcess lifetime peak RSS · ${size(beforeLoad.lifetimePeakResidentBytes)} → " +
            size(afterClose.lifetimePeakResidentBytes)

    fun loadSummary() = "Process RSS · before ${size(beforeLoad.residentBytes)} · loaded ${size(afterLoad.residentBytes)}"

    fun summary(): String {
        val largest = afterRuns.mapNotNull { it.residentBytes }.maxOrNull()
        return loadSummary() +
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
        private set
    var cacheSummary: String? = null
        private set

    suspend fun consume(events: Flow<TokenEvent>, started: Long, host: ConcurrencyLimiter, update: (String) -> Unit): Boolean {
        var stopped = false
        events.collect { event ->
            currentCoroutineContext().ensureActive()
            check(host.snapshot().limit > 0) { "Generation paused. Return to the foreground and retry." }
            if (arrivals.isEmpty() && event.elapsedNs > 0) prefillRate = event.consumed / (event.elapsedNs / 1e9)
            cacheSummary = "Logical feedback · ${event.consumed} rows · ${event.feedbackBytes} B"
            record((elapsedRealtimeNanos() - started) / 1e9, event.changed)
            stopped = event.stopped
            if (event.changed) event.text?.let { text -> withContext(Dispatchers.Main.immediate) { update(text) } }
        }
        return stopped
    }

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
        cacheSummary?.let { lines.add(it) }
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

internal data class HostConditions(val callLimit: Int, val lowPower: Boolean, val thermal: String) {
    // Equal endpoints cannot rule out intermediate throttling.
    fun assessment(others: List<HostConditions>): String = when {
        others.any { it.callLimit != callLimit } -> "grantChanged"
        others.any { it.lowPower != lowPower } -> "powerChanged"
        thermal == "unavailable" || others.any { it.thermal == "unavailable" } -> "incomplete"
        others.any { it.thermal != thermal } -> "thermalChanged"
        else -> "matched"
    }

    fun json() = JSONObject().put("callLimit", callLimit).put("lowPower", lowPower).put("thermal", thermal)
    fun summary() = "$thermal · low power ${if (lowPower) "on" else "off"} · call limit $callLimit"
}

/** Compare the final invocation. Never persist names, error text or tensor contents. */
internal class CpuReference private constructor(
    val before: HostConditions, val after: HostConditions,
    private val samples: List<Long>, private val load: Long, private val comparedBytes: Long, val agrees: Boolean
) {
    private val warm = WarmLatency(samples)

    fun json() = JSONObject().put("before", before.json()).put("after", after.json())
        .put("samplesNanoseconds", JSONArray(samples)).put("warm", warm.json())
        .put("loadNanoseconds", load).put("comparedBytes", comparedBytes).put("agrees", agrees)

    fun summary(): String {
        val median = "%.3f".format(warm.medianNanoseconds / 1e6)
        val result = if (agrees) "Final outputs agree" else "Final outputs differ"
        return "CPU warm median $median ms · $result · $comparedBytes B"
    }

    companion object {
        fun matches(candidate: Tensor, reference: Tensor): Boolean {
            if (candidate.dtype != reference.dtype || !candidate.shape.contentEquals(reference.shape) ||
                candidate.data.size != reference.data.size) return false
            if (reference.dtype != 1) return candidate.data.contentEquals(reference.data)
            if (reference.data.size % 4 != 0) return false
            val actual = ByteBuffer.wrap(candidate.data).order(ByteOrder.LITTLE_ENDIAN)
            val expected = ByteBuffer.wrap(reference.data).order(ByteOrder.LITTLE_ENDIAN)
            while (actual.hasRemaining()) {
                val a = actual.float.toDouble()
                val b = expected.float.toDouble()
                if (!a.isFinite() || !b.isFinite() || abs(a - b) > 1e-5 + 1e-4 * abs(b)) return false
            }
            return true
        }

        fun measure(path: String, limit: Long, host: ConcurrencyLimiter, inputs: Map<String, Tensor>, names: List<String>,
                    candidate: Map<String, Tensor>, count: Int, conditions: () -> HostConditions,
                    checkCancelled: () -> Unit): CpuReference {
            val bytes = candidate.values.sumOf { it.data.size.toLong() }
            require(bytes <= 16 * 1024 * 1024) {
                "Comparison retains up to 16 MiB of outputs. Try a smaller input or measure one session."
            }
            checkCancelled()
            val before = conditions()
            return Session.open(path, diagnostics = true, maxLoadBytes = limit,
                placement = PlacementPolicy.Require(ExecutionDevice.CPU), admission = host).use { cpu ->
                val samples = mutableListOf<Long>()
                var load = 0L
                var agrees = false
                repeat(count) { index ->
                    checkCancelled()
                    val outputs = cpu.run(inputs, names)
                    val stats = cpu.diagnostics()
                    check(stats.device == "cpu" && !stats.mixedPlacement && !stats.fallback) {
                        "Could not confirm a CPU-only reference. Check placement."
                    }
                    samples.add(checkNotNull(stats.lastRunNanoseconds))
                    load = stats.loadNanoseconds
                    if (index == count - 1) {
                        agrees = outputs.isNotEmpty() && outputs.size == candidate.size && outputs.all { (name, tensor) ->
                            candidate[name]?.let { matches(it, tensor) } == true
                        }
                    }
                }
                checkCancelled()
                CpuReference(before, conditions(), samples, load, bytes, agrees)
            }
        }
    }
}
