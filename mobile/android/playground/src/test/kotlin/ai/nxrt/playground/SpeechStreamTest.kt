package ai.nxrt.playground

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class SpeechStreamTest {
    private fun collect(length: Int) = runBlocking {
        speechWindows { samples, offset, requested ->
            val count = minOf(317, requested, length - offset)
            repeat(count) { samples[offset + it] = (offset + it).toFloat() }
            count
        }.toList()
    }

    @Test fun irregularBlocksAndTail() {
        val windows = collect(32640)
        assertEquals(listOf(16000, 32000, 32640), windows.map { it.samples.size })
        assertEquals(listOf(false, false, true), windows.map { it.final })
        for (window in windows) {
            assertTrue(window.samples.indices.all { window.samples[it] == it.toFloat() })
        }
    }

    @Test fun boundedUtterance() {
        assertThrows(IllegalArgumentException::class.java) { collect(1599) }
        assertEquals(1600, collect(1600).single().samples.size)
        val full = collect(200000)
        assertEquals(10, full.size)
        assertEquals(160000, full.single { it.final }.samples.size)
    }
}
