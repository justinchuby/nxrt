package ai.nxrt.playground

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RunMetricsTest {
    @Test fun hostConditionsCoverBothSessions() {
        val base = HostConditions(2, false, "none")
        val reduced = HostConditions(1, true, "critical")
        val missing = base.copy(thermal = "unavailable")
        assertEquals("matched", base.assessment(listOf(base, base, base)))
        assertEquals("grantChanged", base.assessment(listOf(base, reduced, base)))
        assertEquals("thermalChanged", base.assessment(listOf(base, base, base.copy(thermal = "severe"))))
        assertEquals("powerChanged", base.assessment(listOf(base.copy(lowPower = true))))
        assertEquals("incomplete", missing.assessment(listOf(missing)))
        assertEquals("incomplete", base.assessment(listOf(base, base, missing)))
    }

    @Test fun workflowMemoryCheckpoints() {
        val memory = RunMemory(ProcessMemory(100, 900), ProcessMemory(null, null), listOf(ProcessMemory(300, 900)))
        val text = memory.workflowSummary(ProcessMemory(120, 900))
        assertTrue(text.contains("before 100 B · prepared unavailable · returned 300 B · closed 120 B"))
        assertTrue(text.contains("Process lifetime peak RSS · 900 B → 900 B"))
    }

    @Test fun unavailablePlanIsDistinctFromZero() {
        val sample = ProcessMemory(null, null)
        val memory = RunMemory(sample, sample, listOf(sample))
        assertTrue(memory.activationSummary(null).contains("Activation estimate · unavailable"))
        assertTrue(memory.activationSummary(0L).contains("Activation estimate · 0 bytes"))
    }

    @Test fun emptyTokenAndFirstTextHaveDistinctTimestamps() {
        val timing = StreamTiming()
        assertEquals(null, timing.rate)
        timing.record(1.0, false)
        assertEquals(null, timing.firstText)
        timing.record(1.0, true)
        assertEquals(null, timing.rate)
        timing.record(1.5, false)
        assertEquals(4.0, timing.rate)
        assertTrue(!timing.summary().contains("p95"))
        val stream = StreamTiming()
        for (index in 1..21) stream.record(index.toDouble(), index > 1)
        assertEquals(2.0, stream.firstText)
        assertEquals(1.0, stream.rate)
        assertTrue(stream.summary().contains("p95"))
    }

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
