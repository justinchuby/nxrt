package ai.nxrt.consumer

import ai.nxrt.CaptionWindow
import ai.nxrt.Model
import ai.nxrt.NxrtException
import ai.nxrt.SpeechOptions
import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.single
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject

/** Opt-in local fixture. Keep the model outside the minified APK and its size budget. */
class SpeechCheck : Instrumentation() {
    override fun onCreate(arguments: Bundle?) = start()

    override fun onStart() {
        val result = Bundle()
        val code = try {
            val root = File(checkNotNull(targetContext.getExternalFilesDir(null)), "speech")
            runBlocking { verify(root) }
            result.putString("speech", "passed")
            Activity.RESULT_OK
        } catch (error: Throwable) {
            result.putString("failure", error.stackTraceToString())
            Activity.RESULT_CANCELED
        }
        finish(code, result)
    }

    private suspend fun verify(root: File) {
        val fixture = JSONObject(root.resolve("expected.json").readText())
        Model.inspect(root.resolve("speech.nxrtpackage").path).use { model ->
            val descriptors = JSONArray(model.descriptorJson)
            val reference = fixture.getJSONObject("descriptor")
            val descriptor = (0 until descriptors.length()).map { descriptors.getJSONObject(it) }
                .single { it.getString("contract") == reference.getString("contract") }
            check(normalize(descriptor) == normalize(reference)) { "Speech descriptor differs from Rust" }
            val speech = model.prepareSpeech()
            for (language in listOf("en", "zh", "ja")) {
                val expected = fixture.getJSONObject(language)
                val bytes = root.resolve("$language.pcm").readBytes()
                val pcm = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                val options = SpeechOptions(expected.getInt("rate"), checkNotNull(model.speech).windowSamples,
                    timing = true, origin = expected.getLong("origin"), queueItems = 1, inputBytes = bytes.size)
                if (language == "en") {
                    for (bad in listOf(options.copy(sampleRate = 1), options.copy(inputBytes = 4))) {
                        try {
                            speech.captions(flowOf(floatArrayOf(0f, 0f)), bad).single()
                            error("Invalid speech request accepted")
                        } catch (error: NxrtException) {
                            check(!error.message.isNullOrBlank())
                        }
                    }
                    val samples = FloatArray(pcm.limit()).also { pcm.get(it) }
                    Model.inspect(root.resolve("speech.nxrtpackage").path).use { second ->
                        val peer = second.prepareSpeech()
                        coroutineScope {
                            val other = async { peer.captions(flowOf(samples), options.copy(origin = 0)).single() }
                            val primary = speech.captions(flowOf(samples), options).single()
                            val independent = other.await()
                            check(independent.transcript == primary.transcript && independent.coverageStart == 0L)
                            check(primary.coverageStart == options.origin)
                            check(primary.units!!.first().start == independent.units!!.first().start + options.origin)
                        }
                        second.close()
                    }
                }
                for (widths in listOf(listOf(16), listOf(272), listOf(1600),
                    listOf(7, 131, 10, 1001, 911, 993), listOf(pcm.limit()))) {
                    pcm.rewind()
                    val window = speech.captions(flow {
                        var packet = 0
                        while (pcm.hasRemaining()) {
                            val block = FloatArray(minOf(widths[packet++ % widths.size], pcm.remaining()))
                            pcm.get(block)
                            emit(block)
                        }
                    }, options).single()
                    val label = "$language $widths"
                    check(window.transcript == expected.getString("text")) { "Transcript mismatch for $label" }
                    check(window.stop == CaptionWindow.Stop.END && expected.getString("stop") == "end")
                    check(window.sampleRate == options.sampleRate && window.contextStart == options.origin)
                    check(window.coverageStart == options.origin && window.endExclusive == expected.getLong("end"))
                    val units = expected.getJSONArray("units")
                    val aligned = checkNotNull(window.units)
                    check(aligned.size == units.length())
                    aligned.forEachIndexed { index, unit ->
                        val ref = units.getJSONObject(index)
                        check(unit.text == ref.getString("text") && unit.start == ref.getLong("start") &&
                            unit.endExclusive == ref.getLong("end")) { "Alignment mismatch for $label at $index" }
                    }
                }
            }
        }
    }

    private fun normalize(value: Any): Any = when (value) {
        is JSONObject -> value.keys().asSequence().associateWith { normalize(value.get(it)) }
        is JSONArray -> List(value.length()) { normalize(value.get(it)) }
        else -> value
    }
}
