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
    @Test fun nanoAlignment() {
        assertEquals(listOf(0 until 8, 16 until 24),
            NanoAlignment.spans(listOf(0, 0), floatArrayOf(5f, 0f, 0f, 5f, 5f, 0f), 1))
        assertNull(NanoAlignment.spans(listOf(0, 0), floatArrayOf(1f, 0f), 1))
        val anchors = listOf(1, 9, 10, 20)
        assertEquals(anchors, NanoAlignment.refine(anchors, FloatArray(40), 20))
        assertNull(NanoAlignment.refine(listOf(0, 3), FloatArray(40), 3))
    }

    @Test fun nanoSegments() {
        val segment = CaptionSegment()
        val silence = FloatArray(1600)
        val speech = FloatArray(1600) { 0.2f }
        repeat(25) { assertNull(segment.push(silence)) }
        repeat(19) { assertNull(segment.push(speech)) }
        assertFalse(requireNotNull(segment.push(speech)).final)
        repeat(7) { assertNull(segment.push(silence)) }
        assertTrue(requireNotNull(segment.push(silence)).final)
        assertNull(segment.finish())
        val events = (0 until 150).mapNotNull { segment.push(speech) }
        assertEquals(listOf(32000, 80000, 160000, 240000), events.map { it.audio.size })
        assertEquals(listOf(false, false, false, true), events.map { it.final })
        repeat(3) { assertNull(segment.push(speech)) }
        assertEquals(4800, segment.finish()?.audio?.size)
        assertNull(segment.finish())
    }

    @Test fun captionTiming() {
        val timing = CaptionTiming()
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

    @Test fun continuousWindowsRetainLookaheadAcrossArbitraryBlocks() = runBlocking {
        val windows = CaptionWindows()
        var step = 0
        var sample = 0
        repeat(1200) {
            windows.push(FloatArray(317) { (sample++).toFloat() }) { block ->
                assertEquals(7440, block.size)
                for (i in block.indices) {
                    val index = step * 5120 + i - 120
                    assertEquals((if (index < 0) -index - 1 else index).toFloat(), block[i], 0f)
                }
                step++
            }
        }
        assertEquals(1 + (sample + 120 - 7440) / 5120, step)
    }

    @Test fun synthesis() {
        val vocab = mapOf('k' to 0L, 'a' to 26L, ' ' to 19L)
        assertArrayEquals(longArrayOf(0, 0, 0, 19, 0, 26, 0), voiceIds(" K, a!", vocab::getValue))
        for (text in listOf("", "!!!", "A2", "你好", "a".repeat(101))) {
            assertThrows(IllegalArgumentException::class.java) { voiceIds(text, vocab::getValue) }
        }
        val output = Tensor.floats(longArrayOf(1, 3), floatArrayOf(-1.2f, .5f, 1.2f))
        assertArrayEquals(shortArrayOf(-32767, 16383, 32767), voicePcm(output))
        for (bad in listOf(0f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) {
                voicePcm(Tensor.floats(longArrayOf(1, 1), floatArrayOf(bad)))
            }
        }
        assertThrows(IllegalArgumentException::class.java) {
            voicePcm(Tensor.floats(longArrayOf(1), floatArrayOf(1f)))
        }
    }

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
