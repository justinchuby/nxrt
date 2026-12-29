package ai.nxrt.playground

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RunMemoryTest {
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
