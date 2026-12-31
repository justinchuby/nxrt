package ai.nxrt

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.single
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.yield
import org.junit.Assume.assumeTrue
import org.junit.Test

class SpeechTest {
    @Test
    fun captions() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("speech") == "true")
        val root = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "speech")
        runBlocking {
            Model.inspect(File(root, "speech.nxrtpackage").path).use { model ->
                val speech = model.prepareSpeech()
                val options = SpeechOptions(16000, 560000, origin = 12345, timing = true, queueItems = 1)
                var metrics: StreamMetrics? = null
                val idle = launch {
                    speech.captions(flow { awaitCancellation() }, options) { metrics = it }.single()
                }
                yield()
                idle.cancelAndJoin()
                check(metrics?.cancellationToOutcomeNs != null && metrics?.firstPublicationNs == null)
                for ((locale, phrase, first) in listOf(
                    Triple("en", "yellow lamps", 18585L),
                    Triple("zh", "研究", 17465L),
                    Triple("ja", "看板", 41785L)
                )) {
                    val bytes = File(root, "$locale.pcm").readBytes()
                    val input = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                    val window = speech.captions(flow {
                        while (input.hasRemaining()) {
                            val chunk = FloatArray(minOf(input.remaining(), 272))
                            input.get(chunk)
                            emit(chunk)
                        }
                    }, options) { metrics = it }.single()
                    val trace = checkNotNull(metrics)
                    check(trace.input.accepted == (bytes.size / 4L + 271) / 272)
                    check(trace.input.peakItems == 1L && trace.input.peakBytes <= 272 * 4L)
                    check(trace.output.accepted == 1L && trace.output.peakItems == 1L)
                    check(trace.firstPublicationNs != null && trace.cancellationToOutcomeNs == null)
                    check(phrase in window.transcript && window.stop == CaptionWindow.Stop.END)
                    check(window.coverageStart == options.origin && window.endExclusive == options.origin + bytes.size / 4)
                    check(window.units!!.first().start == first)
                    if (locale == "en") {
                        val expanded = FloatArray(input.limit() * 3 + 1) { i ->
                            if (i / 3 == input.limit()) 0f else input.get(i / 3)
                        }
                        val converted = speech.captions(flow { emit(expanded) },
                            options.copy(sampleRate = 48000, resample = true, inputBytes = expanded.size * 4)).single()
                        check(phrase in converted.transcript && converted.sampleRate == 48000)
                        check(converted.endExclusive == options.origin + expanded.size)
                        check(converted.units!!.all { it.start >= options.origin && it.endExclusive <= converted.endExclusive })
                    }
                }
            }
        }
    }
}
