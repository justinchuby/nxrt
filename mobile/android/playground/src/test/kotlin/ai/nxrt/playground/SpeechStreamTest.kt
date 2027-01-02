package ai.nxrt.playground

import ai.nxrt.Tensor
import kotlin.time.Duration.Companion.milliseconds
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class SpeechStreamTest {
    @Test fun packageSpeechWindows() {
        fun accepted(rate: Int, window: Int) =
            ai.nxrt.SpeechCapability(rate, window, 0, emptyList(), emptyList(), "default").supportedWindow()
        assertTrue(accepted(8000, 480000))
        assertFalse(accepted(8000, 480001))
        assertTrue(accepted(48000, 960000))
        assertFalse(accepted(48000, 960001))
        assertFalse(accepted(192001, 64000))
        assertFalse(accepted(16000, 0))
    }

    @Test fun captionTiming() {
        val timing = CaptionTiming(320.milliseconds)
        assertNull(timing.factor)
        assertEquals("", timing.summary())
        timing.record(160.milliseconds)
        assertEquals(0.5, timing.factor!!, 1e-12)
        timing.record(320.milliseconds)
        timing.record(480.milliseconds)
        assertEquals(1.0, timing.factor!!, 1e-12)
        assertEquals(480.milliseconds, timing.longest)
        assertEquals(1L, timing.slow)
        assertEquals(3L, timing.steps)
    }

    @Test fun shortReadsKeepFinalPartialBlock() = runBlocking {
        var source = 0
        val blocks = captureBlocks { samples, offset, requested ->
            val n = minOf(317, requested, 3289 - source)
            repeat(n) { samples[offset + it] = (source++).toFloat() }
            n
        }.captionQueue().toList()
        assertEquals(listOf(1600, 1600, 89), blocks.map { it.size })
        assertEquals((0 until 3289).map { it.toFloat() }, blocks.flatMap { it.asList() })
    }

    @Test fun leavingCaptionsCancelsBlockedSource() = runBlocking {
        var closed = false
        val first = flow {
            try {
                emit(FloatArray(1600))
                awaitCancellation()
            } finally {
                closed = true
            }
        }.captionQueue().first()
        assertEquals(1600, first.size)
        assertTrue(closed)
    }

    @Test fun stalledRecognizerReleasesRecorder() {
        var closed = false
        val error = assertThrows(IllegalStateException::class.java) {
            runBlocking {
                flow {
                    try {
                        repeat(100) { emit(FloatArray(1600)) }
                    } finally {
                        closed = true
                    }
                }.captionQueue().collect { awaitCancellation() }
            }
        }
        assertTrue(closed)
        assertTrue(error.message.orEmpty().contains("overrun"))
    }

    @Test fun synthesis() {
        val output = Tensor.floats(longArrayOf(1, 3), floatArrayOf(-1.2f, .5f, 1.2f))
        assertArrayEquals(shortArrayOf(-32767, 16383, 32767), voicePcm(output, 22050))
        for (bad in listOf(0f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) {
                voicePcm(Tensor.floats(longArrayOf(1, 1), floatArrayOf(bad)), 16000)
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            voicePcm(Tensor.floats(longArrayOf(1), floatArrayOf(1f)), 16000)
        }
    }

    private fun collect(length: Int, cap: Int = 160000) = runBlocking {
        kotlinx.coroutines.flow.flow {
            for (start in 0 until length step 317) {
                emit(FloatArray(minOf(317, length - start)) { (start + it).toFloat() })
            }
        }.speechWindows(16000, cap).toList()
    }

    @Test fun irregularBlocksAndTail() {
        val windows = collect(32640)
        assertEquals(listOf(16000, 32000, 32640), windows.map { it.samples.size })
        assertEquals(listOf(false, false, true), windows.map { it.final })
        for (window in windows) {
            assertTrue(window.samples.indices.all { window.samples[it] == it.toFloat() })
        }
    }

    @Test fun packageCtcLimit() {
        val windows = collect(40000, 17137)
        assertEquals(listOf(16000, 17137), windows.map { it.samples.size })
        assertTrue(windows.last().final)
        assertEquals(17136f, windows.last().samples.last(), 0f)
        val source = CTCSource.Package({ error("unexpected open") }, "listen", 1000, 17137, 16000)
        source.checkClip(17137)
        assertThrows(IllegalArgumentException::class.java) { source.checkClip(17138) }
    }

    @Test fun boundedUtterance() {
        assertThrows(IllegalArgumentException::class.java) { collect(1599) }
        assertEquals(1600, collect(1600).single().samples.size)
        val full = collect(200000)
        assertEquals(10, full.size)
        assertEquals(160000, full.single { it.final }.samples.size)
    }
}
