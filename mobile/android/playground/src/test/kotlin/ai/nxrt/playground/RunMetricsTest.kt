package ai.nxrt.playground

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RunMetricsTest {
    @Test fun speechFactorIncludesAllStages() {
        val timing = SpeechTiming(32640, 20_000_000, 190_000_000, 800_000_000, 10_000_000)
        assertEquals(2.04, timing.audioSeconds, 1e-12)
        assertEquals(1_020_000_000L, timing.elapsedNs)
        assertEquals(0.5, timing.realTimeFactor, 1e-12)
    }

    @Test fun warmSeriesExcludesFirstAndUsesNearestRank() {
        val short = WarmLatency(listOf(Long.MAX_VALUE, 4, 2, 3, 1))
        assertEquals(4, short.count)
        assertEquals(2.5, short.medianNanoseconds, 0.0)
        assertEquals(kotlin.math.sqrt(1.25), short.populationStdDevNanoseconds, 1e-12)
        assertTrue(!short.json().has("p95Nanoseconds"))
        val long = WarmLatency(listOf(Long.MAX_VALUE) + (50L downTo 1L))
        assertEquals(25.5, long.medianNanoseconds, 0.0)
        assertEquals(48L, long.json().getLong("p95Nanoseconds"))
    }

    @Test fun parsesOnlyValidKiBCounters() {
        assertEquals(ProcessMemory(1024, 8192), ProcessMemory.parse(sequenceOf(
            "Name: private", "VmHWM:\t 8 kB", "VmRSS: 1 kB"
        )))
        assertEquals(ProcessMemory(null, null), ProcessMemory.parse(sequenceOf(
            "VmRSS: 0 kB", "VmHWM: 5 MB", "VmRSS: 9223372036854775807 kB", "VmHWM: -1 kB"
        )))
    }

    @Test fun separatesEarlierPeakAndOmitsMissingCounters() {
        val missing = ProcessMemory(null, null)
        val sample = ProcessMemory(1024, 8192)
        val report = RunMemory(sample, missing, listOf(sample, missing, sample, missing, sample))
        assertTrue(report.summary().contains("Largest post-run RSS · 1024 B"))
        assertTrue(report.summary().contains("8192 B → 8192 B"))
        assertTrue(report.summary().contains("loaded unavailable"))
        val runs = report.json().getJSONArray("afterRuns")
        assertEquals(5, runs.length())
        assertEquals(0, runs.getJSONObject(1).length())
        assertEquals(2, runs.getJSONObject(0).length())
        assertEquals(1024L, runs.getJSONObject(0).getLong("residentBytes"))
        assertEquals(8192L, runs.getJSONObject(0).getLong("lifetimePeakResidentBytes"))
    }
}
