package ai.nxrt.playground

import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
import ai.nxrt.GenerationModel
import kotlinx.coroutines.flow.toList
import ai.nxrt.HubInstaller
import android.os.Build
import ai.nxrt.HubArtifact
import ai.nxrt.Tensor
import ai.nxrt.withUtterances
import ai.nxrt.resampledPCM
import kotlinx.coroutines.flow.flow
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test

class PlaygroundTest {
    @get:Rule val ui = createAndroidComposeRule<PlaygroundActivity>()

    @Test fun groundedPhotoChat() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("grounded") == "true")
        val cache = InstrumentationRegistry.getInstrumentation().targetContext.cacheDir
        val file = File(cache, "grounded.nxrtpackage")
        ai.nxrt.Model.withInspected(file.absolutePath, 600_000_000) { owner ->
            val choice = owner.generationChoices.single { it.rgb != null }
            val program = owner.prepareGeneration(choice)
            suspend fun check(rgb: Tensor, expected: String, vararg prompts: String) {
                val options = ChatOptions(8192, 16384, image = ChatOptions.Image(0, rgb))
                val history = mutableListOf<ChatMessage>()
                for (prompt in prompts) {
                    history.add(ChatMessage(ChatMessage.Role.USER, prompt))
                    val events = program.generate(GenerationModel.Input.Chat(history.toList(), options), 6).toList()
                    val answer = events.mapNotNull { it.text }.last()
                    assertEquals(expected, answer.lowercase().trim { !it.isLetter() })
                    history.add(ChatMessage(ChatMessage.Role.ASSISTANT, answer))
                }
            }
            for ((color, channel) in listOf("red" to 0, "blue" to 2)) {
                val pixels = ByteArray(32 * 32 * 3) { if (it % 3 == channel) -1 else 0 }
                check(Tensor(2, longArrayOf(1,32,32,3), pixels), color,
                    "What color is the image? Answer in one word.", "What was the color again? One word.")
            }
            val context = InstrumentationRegistry.getInstrumentation().targetContext
            check(context.photo(null, null).input(), "cat", "What animal is shown? Answer in one word.")
        }
    }

    @Test fun photoChat() = runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("chat", ".nxrtpackage", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("photoChat.nxrtpackage").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            ai.nxrt.Model.withInspected(file.absolutePath, 1000000) { owner ->
                val choice = owner.generationChoices.single()
                assertEquals("photo", choice.rgb)
                val program = owner.prepareGeneration(choice)
                val question = ChatMessage(ChatMessage.Role.USER, "color")
                suspend fun ask(rgb: Tensor?, messages: List<ChatMessage>): Pair<String?, Long> {
                    val options = ChatOptions(1024, 10000, image = rgb?.let { ChatOptions.Image(0, it) })
                    val events = program.generate(GenerationModel.Input.Chat(messages, options), 4).toList()
                    assertTrue(events.last().stopped)
                    return events.mapNotNull { it.text }.lastOrNull() to events.first().consumed
                }
                for ((bytes, label) in listOf(byteArrayOf(-1,0,0) to "red", byteArrayOf(0,-1,0) to "green")) {
                    val rgb = Tensor(2, longArrayOf(1,1,1,3), bytes)
                    assertEquals(label to 3L, ask(rgb, listOf(question)))
                    assertEquals(label to 5L, ask(rgb, listOf(question, ChatMessage(ChatMessage.Role.ASSISTANT, label),
                        ChatMessage(ChatMessage.Role.USER, "again"))))
                }
                val error = runCatching { ask(null, listOf(question)) }.exceptionOrNull()
                assertTrue(error.toString(), error?.message?.contains("RGB") == true)
            }
        } finally {
            file.delete()
        }
    }

    @Test fun packageSampleRate() = runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val context = runner.targetContext
        val root = java.nio.file.Files.createTempDirectory("clip-rate").toFile()
        try {
            for (name in listOf("clipRate.json", "clipRate.onnx.textproto", "clipRate.txt")) {
                runner.context.assets.open(name).use {
                    java.nio.file.Files.copy(it, File(root, if (name.endsWith(".json")) "inference_metadata.json" else name).toPath())
                }
            }
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                val source = ai.nxrt.Model.withInspected(root.absolutePath, 1000000, host) { model ->
                    val descriptor = model.descriptors.single { it.ctc != null }
                    val clip = requireNotNull(descriptor.ctc)
                    CTCSource.Package({ root }, descriptor.entry, 1000000, clip.maxSamples.toInt(), clip.sampleRate.toInt())
                }
                val result = context.transcribe(null, source, host)
                assertEquals("complete", result.text)
                assertEquals(2.04, requireNotNull(result.timing).audioSeconds, 0.00001)
                var final = ""
                context.streamSpeech(source, host, true, CompletableDeferred(), {}) { text, count, done ->
                    if (done) {
                        assertEquals(48960, count)
                        final = text
                    }
                }
                assertEquals("complete", final)
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun continuousResampling() = runBlocking {
        for ((rate, target) in listOf(8000 to 16000, 44100 to 16000, 48000 to 24000, 16000 to 16000, 16000 to 8000)) {
            val signal = FloatArray(rate) { (it % 301) / 301f }
            suspend fun convert(block: Int): FloatArray {
                val output = FloatArray(target)
                var count = 0
                flow {
                    emit(floatArrayOf())
                    for (start in signal.indices step block) {
                        emit(signal.copyOfRange(start, minOf(start + block, rate)))
                    }
                }.resampledPCM(rate, target).collect {
                    assertTrue(it.isNotEmpty())
                    it.copyInto(output, count)
                    count += it.size
                }
                assertEquals(target, count)
                return output
            }
            val split = convert(997)
            assertArrayEquals(convert(rate), split, 0f)
            if (rate == target) assertArrayEquals(signal, split, 0f)
        }
        try {
            flow {
                emit(floatArrayOf(1f))
                throw kotlinx.coroutines.CancellationException()
            }.resampledPCM(16000, 24000).collect { fail("Unexpected tail") }
            fail("Lost cancellation")
        } catch (_: kotlinx.coroutines.CancellationException) {}
    }

    @Test fun nanoSegments() {
        val policy = checkNotNull(ai.nxrt.Utterances::class.java.getResourceAsStream("/nanoFeatures/paired.json")).use { it.readBytes() }
        ai.nxrt.Utterances(policy, sampleRate = 16000, maxSamples = 240000).use { segment ->
            val silence = FloatArray(1600)
            val speech = FloatArray(1600) { 0.2f }
            repeat(25) { assertNull(segment.push(silence)) }
            repeat(19) { assertNull(segment.push(speech)) }
            assertFalse(requireNotNull(segment.push(speech)).final)
            repeat(7) { assertNull(segment.push(silence)) }
            val first = requireNotNull(segment.push(silence))
            assertTrue(first.final)
            assertEquals(40000L, first.start)
            assertEquals(84800L, first.endExclusive)
            assertEquals(34400, first.audio.size)
            val events = (0 until 150).mapNotNull { segment.push(speech) }
            assertEquals(listOf(32000, 80000, 160000, 240000), events.map { it.audio.size })
            assertEquals(listOf(false, false, false, true), events.map { it.final })
            repeat(3) { assertNull(segment.push(speech)) }
            assertEquals(4800, segment.finish()?.audio?.size)
            assertNull(segment.finish())
        }
    }

    @Test fun captionSourceLifetime() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val folder = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "invalid-caption").toFile()
        try {
            val plan = CaptionPlan.installed({ folder }, "missing", 1024, segmented = true)
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                runBlocking {
                    var ready = false
                    val failure = runCatching {
                        plan.run(context, host, false, kotlinx.coroutines.CompletableDeferred(),
                            {}, { ready = true }, { _, _ -> })
                    }.exceptionOrNull()
                    check(failure != null && failure !is kotlinx.coroutines.CancellationException)
                    check(!ready && folder.isDirectory)
                }
            }
        } finally {
            folder.delete()
        }
    }

    @Test fun exampleBindings() {
        val examples = InstrumentationRegistry.getInstrumentation().targetContext.examples(null)
        for ((scene, folder, alias) in listOf(
            Triple(Scene.Story, "tiny", "text.json"), Triple(Scene.Decision, "mnli", "pair.json"),
            Triple(Scene.Voice, "mms", "vocab.json")
        )) {
            val pins = checkNotNull(examples[scene]).files
            val reversed = ai.nxrt.HubSelection(pins[1], listOf(pins[0]), HubInstaller.ceiling)
            val files = CatalogFiles(folder, reversed)
            assertEquals(pins[0].descriptor, files.aliases.getValue("model.onnx").descriptor)
            assertEquals(pins[1].descriptor, files.aliases.getValue(alias).descriptor)
            val partial = ai.nxrt.HubSelection(pins[0], emptyList(), HubInstaller.ceiling)
            assertTrue(runCatching { CatalogFiles(folder, partial) }.isFailure)
        }
        val story = checkNotNull(examples[Scene.Story]).selection
        assertTrue(runCatching { CatalogFiles("mnli", story) }.isFailure)
    }

    @Test fun captionBindings() {
        val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        fun pins(name: String) = ai.nxrt.HubSelection.restore(
            assets.open(name).bufferedReader().use { it.readText() }, HubInstaller.ceiling).files
        fun reversed(files: List<HubArtifact>) =
            ai.nxrt.HubSelection(files.last(), files.dropLast(1).reversed(), HubInstaller.ceiling)
        val nano = pins("cohere.json")
        val aliases = CatalogFiles("nanoFeatures", reversed(nano)).aliases
        fun path(pin: HubArtifact?) = org.json.JSONObject(checkNotNull(pin).descriptor).getString("filename")
        assertEquals("tokenizer.json", path(aliases["tokenizer.json"]))
        assertEquals("alignment_tokenizer/tokenizer.json", path(aliases["alignment_tokenizer.json"]))
        val live = pins("starling.json")
        val catalog = CatalogFiles("starlingEncoder", reversed(live))
        assertTrue(path(catalog.aliases["encoder.onnx"]).startsWith("encoder-"))
        assertEquals(listOf("zh.wav", "en.wav", "ja.wav"), catalog.samples.map { it.filename })
        assertTrue(runCatching { CatalogFiles("nanoFeatures", reversed(nano.dropLast(1))) }
            .exceptionOrNull() is IllegalArgumentException)
    }

    @Test fun catalogCaptions() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("q4") == "true")
        repeat(2) { checkCatalogCaptions() }
    }

    private fun checkCatalogCaptions() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        fun pins(name: String) = ai.nxrt.HubSelection.restore(
            context.assets.open(name).bufferedReader().use { it.readText() }, HubInstaller.ceiling)
        val samples = File(context.cacheDir, "nxrt-caption-samples")
        CatalogFiles("starlingEncoder", pins("starling.json")).samples.forEach { it.open(samples) }
        var lines = ""
        var text = ""
        fun rssBytes() = ProcessMemory.read().residentBytes?.toString() ?: "unknown"
        val before = rssBytes()
        var readyAt: Long? = null
        var firstDraft: Long? = null
        var firstFinal: Long? = null
        val residentBytes = mutableListOf<Long?>()
        var drafts = 0
        var finals = 0
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            runBlocking {
                CaptionPlan.nano(pins("cohere.json"), File(context.cacheDir, "q4")).run(context, host, true,
                    kotlinx.coroutines.CompletableDeferred(), { lines = it }, { readyAt = System.nanoTime() }) { value, metric ->
                    val elapsed = readyAt?.let { System.nanoTime() - it }
                    if (metric.startsWith("Draft")) {
                        drafts++
                        if (firstDraft == null && value.isNotEmpty()) firstDraft = elapsed
                    }
                    if (metric.startsWith("Final")) {
                        if (firstFinal == null && value.isNotEmpty()) firstFinal = elapsed
                        residentBytes.add(ProcessMemory.read().residentBytes)
                        finals++
                        text = value
                    }
                }
            }
        }
        fun digest(value: String) = java.security.MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray()).joinToString("") { "%02x".format(it) }
        val after = rssBytes()
        val draft = checkNotNull(firstDraft)
        val final = checkNotNull(firstFinal)
        check(draft < final)
        InstrumentationRegistry.getInstrumentation().sendStatus(2, android.os.Bundle().apply {
            putDouble("readyToDraftMs", draft / 1e6)
            putDouble("readyToFinalMs", final / 1e6)
            putString("beforeLoadRSSBytes", before)
            putString("afterCloseRSSBytes", after)
            putString("finalRSSBytes", residentBytes.joinToString(",") { it?.toString() ?: "unknown" })
        })
        assertEquals(7, drafts)
        assertEquals(3, finals)
        // Full UTF-8 transcript and timeline from the pinned three-language run.
        assertEquals("36bd8ff29312b18c68b6f1502d5b65be8f2ab4fad0032b8b05eb59927341465b", digest(text))
        assertEquals("bb8efd3a4750c8c289acf9139747693537b3b472c2bd1b2fe6cf72f54444b0f0", digest(lines))
        check(listOf("研究", "lamps", "看板").all { it in text }) { text }
        check("00:" in lines && "lamps" in lines) { lines }
    }

    @Test fun storyCompletion() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        // Inspect a leased installation and leave the staged model reusable.
        val root = ai.nxrt.ModelStore.destination(context.cacheDir)
        try {
            check(File(context.cacheDir, "story").copyRecursively(root))
            val workflow = checkNotNull(context.examples(Scene.Story)[Scene.Story]?.workflow)
            val stories = Stories(workflow)
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                var story = ""
                val choices = runBlocking { stories.inspect(root, host) }.associateBy { it.name }
                assertEquals(setOf("generate", "sample"), choices.keys)
                val timing = runBlocking { stories.generate(root, host, "Once upon a time", choices.getValue("generate")) { story = it } }
                assertTrue(story, story.startsWith("Once upon a time, there was a little girl"))
                assertTrue(timing.summary().contains("32 token events"))
                assertTrue((timing.prefillRate ?: 0.0) > 0.0)
                assertEquals("Logical feedback · 35 rows · 143360 B", timing.cacheSummary)
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun cancelStoryAndRetry() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "story")
        val workflow = checkNotNull(context.examples(Scene.Story)[Scene.Story]?.workflow)
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            runBlocking {
                withTimeout(90_000) {
                    workflow.withModel(root, 16_000_000, host) { owner ->
                        val choice = owner.generationChoices.single { it.name == "generate" }
                        assertEquals(4096L, choice.feedbackBytesPerRow)
                        assertEquals(0L, choice.feedbackBytes(0))
                        assertEquals(null, choice.feedbackBytes(choice.maxRows + 1))
                        assertEquals(64, choice.budget(32).prompt)
                        val decoder = owner.prepareGeneration(choice)
                        val traces = mutableListOf<ai.nxrt.StreamMetrics>()
                        fun tokens() = decoder.generate(ai.nxrt.GenerationModel.Input.Text("Once upon a time"), 32,
                            queueItems = 1, outputBytes = 4096, rendering = ai.nxrt.TokenRendering.WITH_PROMPT,
                            onMetrics = { traces.add(it) })
                        fun settled(cancelled: Boolean): ai.nxrt.StreamMetrics {
                            assertEquals(0, host.snapshot().active)
                            val trace = traces.single()
                            traces.clear()
                            assertEquals(1L, trace.output.peakItems)
                            assertTrue(trace.output.peakBytes in 1L..4096L)
                            assertNotNull(trace.firstPublicationNs)
                            assertEquals(cancelled, trace.cancellationToOutcomeNs != null)
                            return trace
                        }
                        fun revokeDuringRun() {
                            host.setLimit(0)
                            assertEquals(ai.nxrt.ConcurrencyLimiter.Snapshot(0, 1), host.snapshot())
                        }
                        suspend fun checkPausedAndResume() {
                            assertEquals(ai.nxrt.ConcurrencyLimiter.Snapshot(0, 0), host.snapshot())
                            try {
                                tokens().collect { fail("Paused host published a token") }
                                fail("Paused host admitted a new stream")
                            } catch (error: ai.nxrt.NxrtException) {
                                assertTrue(error.message.orEmpty().contains("admission denied"))
                            }
                            assertTrue(traces.isEmpty())
                            assertEquals(0, host.snapshot().active)
                            host.setLimit(1)
                        }
                        suspend fun complete(revoke: Boolean = false): List<ai.nxrt.TokenEvent> {
                            val events = mutableListOf<ai.nxrt.TokenEvent>()
                            tokens().collect {
                                events.add(it)
                                if (revoke && events.size == 7) revokeDuringRun()
                            }
                            assertEquals(32, events.size)
                            events.forEach { assertEquals(it.feedbackBytes, choice.feedbackBytes(it.consumed)) }
                            assertEquals(32L, settled(false).output.accepted)
                            return events.map { it.copy(elapsedNs = 0) }
                        }
                        val reference = complete()
                        for ((count, revoke) in listOf(1 to false, 7 to false, 1 to true, 7 to true)) {
                            val prefix = mutableListOf<ai.nxrt.TokenEvent>()
                            coroutineScope {
                                val paused = CompletableDeferred<Unit>()
                                val reader = launch {
                                    tokens().collect {
                                        prefix.add(it.copy(elapsedNs = 0))
                                        if (prefix.size == count) {
                                            paused.complete(Unit)
                                            awaitCancellation()
                                        }
                                    }
                                    error("Reader finished before cancellation")
                                }
                                paused.await()
                                // Keep the consumer suspended until the single queue slot fills.
                                delay(500)
                                if (revoke) revokeDuringRun()
                                reader.cancelAndJoin()
                            }
                            val trace = settled(true)
                            assertTrue(trace.toString(), trace.output.blockedAttempts > 0)
                            assertEquals(count + 1L, trace.output.accepted)
                            assertEquals(reference.take(count), prefix)
                            if (revoke) checkPausedAndResume()
                            assertEquals(reference, complete())
                        }
                        // Revocation alone must let an admitted stream finish.
                        assertEquals(reference, complete(revoke = true))
                        checkPausedAndResume()
                        assertEquals(reference, complete())
                    }
                }
            }
        }
    }

    @Test fun entailment() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "decision")
        val workflow = checkNotNull(context.examples(Scene.Decision)[Scene.Decision]?.workflow)
        val decision = Decision(workflow)
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            runBlocking {
                for ((ticket, team) in listOf(billingTicket to "Billing", "My computer crashes when I open the app." to "Technical")) {
                    val lines = decision.analyze(root, host, ticket, "The customer wants a refund.")
                    assertEquals("Suggested team · $team", lines.first())
                    assertTrue(lines[1].startsWith("$team "))
                    assertEquals(3, lines[1].split(" · ").size)
                    val changed = decision.analyze(root, host, ticket, "The customer is happy.")
                    assertEquals(lines.take(2), changed.take(2))
                }
                val error = runCatching { decision.analyze(root, host, "word ".repeat(128), "test") }.exceptionOrNull()
                assertTrue(error.toString(), error?.message?.contains("128") == true)
            }
        }
    }

    @Test fun exampleVoice() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "catalog")
        val workflow = checkNotNull(context.examples(Scene.Voice)[Scene.Voice]?.workflow)
        val pins = ai.nxrt.ModelStore.destination(context.cacheDir)
        check(pins.mkdir())
        try {
            File(root, "mms.onnx").copyTo(workflow.aliases.getValue("model.onnx").file(pins))
            File(root, "vocab.json").copyTo(workflow.aliases.getValue("vocab.json").file(pins))
            val voice = Synthesis(workflow)
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                val capability = voice.inspect(pins, host)
                assertEquals(100L, capability.maxUtf8Bytes)
                assertEquals(16000L, capability.sampleRate)
                check(capability.lowercaseAscii && 'a' in capability.alphabet)
                val clip = voice.render(pins, host, "HelLo, world!")
                assertEquals(capability.sampleRate.toInt(), clip.rate)
                check(clip.samples.isNotEmpty())
            }
        } finally {
            pins.deleteRecursively()
        }
    }

    @Test fun transducerCaptionPlan() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "transducer")
        val selection = ai.nxrt.HubSelection.restore(
            context.assets.open("starling.json").bufferedReader().use { it.readText() }, HubInstaller.ceiling)
        val catalog = CatalogFiles("starlingEncoder", selection)
        val pins = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "caption-pins").toFile()
        try {
            for ((name, pin) in catalog.aliases) {
                File(root, name).copyTo(pin.file(pins))
            }
            for (pin in catalog.samples) {
                File(root, pin.url.path.substringAfterLast('/')).copyTo(pin.file(pins))
            }
            var text = ""
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                CaptionPlan.starling(selection, pins).run(context, host, true, kotlinx.coroutines.CompletableDeferred(),
                    {}, {}, { value, _ -> text = value })
            }
            for (word in listOf("研究", "LIGHT", "看板")) assertTrue(text, text.contains(word))
        } finally {
            pins.deleteRecursively()
        }
    }

    @Test fun transducer() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "transducer")
        val files = listOf("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt").map { File(root, it) to it }
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            context.withTransducer(files, host) { model ->
                val error = runCatching { model.prepareTransducer("missing-transducer") }.exceptionOrNull()
                assertTrue(error.toString(), error?.message?.contains("missing-transducer") == true)
            }
            context.withTransducer(files, host) { model ->
                assertEquals(5120, model.captionInterface()?.transducer?.hop)
                assertTrue(model.transducerCapability("missing-transducer") == null)
                assertEquals(5120, model.transducer?.hop)
                val profile = checkNotNull(model.transducerCapability("transducer"))
                assertEquals(7440, profile.window)
                val recognizer = model.prepareTransducer()
                var reference: List<String>? = null
                for (size in listOf(1600, 4093)) {
                    val source = kotlinx.coroutines.flow.flow {
                        for (name in listOf("zh", "en", "ja")) {
                            val pcm = context.waveform(null, File(root, "$name.wav")).toFloatArray() + FloatArray(32000)
                            for (i in pcm.indices step size) emit(pcm.copyOfRange(i, minOf(i + size, pcm.size)))
                        }
                    }
                    val deltas = mutableListOf<String>()
                    recognizer.steps(source, 16000, 32000, lineBreakAfter = 30, queueItems = 1).collect {
                        assertEquals(deltas.size >= 100, it.flushing)
                        deltas.add(it.delta)
                    }
                    assertEquals(103, deltas.size)
                    if (reference != null) assertEquals(reference, deltas)
                    val text = deltas.joinToString("")
                    for (word in listOf("研究", "LIGHT", "看板")) assertTrue(text, text.contains(word))
                    reference = deltas
                }
            }
        }
    }

    @Test fun acousticWorkflow() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val graph = File(context.cacheDir, "catalog/nemo.onnx")
        val samples = context.waveform(null)
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            context.withCTC(graph, host) { recognizer ->
                val prefix = Tensor.floats(longArrayOf(1, 16000), samples.toFloatArray().copyOf(16000))
                recognizer.transcribe(prefix, 16000)
                check(recognizer.transcribe(samples, 16000) == "where is my brother now")
            }
        }
    }

    @Test fun catalogTensors() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("catalog") == "true")
        val root = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "catalog")
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            suspend fun run(name: String, inputs: Map<String, Tensor>, key: String): Tensor =
                Stage.withModel(name, File(root, "$name.onnx"), admission = host) {
                    val result = it.prepareTensors().run(inputs, listOf(key)).getValue(key)
                    check(result.toFloatArray().all { value -> value.isFinite() }) { name }
                    result
                }
            fun zeros(vararg dims: Long) = Tensor.floats(dims, FloatArray(dims.reduce(Long::times).toInt()))
            suspend fun compare(name: String, input: Tensor, scores: Tensor) {
                val graph = File(root, "$name.onnx")
                val result = Stage.withModel(name, graph, admission = host) { it.prepareClassifier().classify(input) }
                val logits = scores.toFloatArray()
                check(result.indices.size == logits.size)
                check(result.indices.first() == logits.indices.maxBy { logits[it] }.toLong())
                check(kotlin.math.abs(result.probabilities.sum() - 1f) < 0.00001f)
                Stage.withModel(name, graph, admission = host) { model ->
                    val dynamic = model.prepareTensors(contract = "pkg.nxrt.classification")
                    val values = dynamic.run(mapOf("input" to input), listOf("probabilities", "indices"))
                    check(result.indices.contentEquals(values.getValue("indices").toLongArray()))
                    check(result.probabilities.contentEquals(values.getValue("probabilities").toFloatArray()))
                }
            }
            val pixels = zeros(1, 1, 28, 28)
            val digit = run("mnist", mapOf("image" to pixels), "scores")
            compare("mnist", pixels, digit)
            check(digit.shape.contentEquals(longArrayOf(1, 10)))
            val context = InstrumentationRegistry.getInstrumentation().targetContext
            val input = context.withNormalizer(host) {
                val rgb = Tensor(2, longArrayOf(1, 224, 224, 3), ByteArray(224 * 224 * 3))
                it.run(mapOf("rgb" to rgb), listOf("input"))
            }
            val scores = run("mobilenet", input, "output")
            check(scores.toFloatArray().size == 1000)
            compare("mobilenet", input.getValue("input"), scores)
            val source = runBlocking { context.photo(null, crop = null) }
            context.withClassifier(File(root, "mobilenet.onnx"), host) {
                val (preview, prediction) = it.predict(source)
                check(preview.width == 224 && preview.height == 224)
                check(prediction.subject?.contains("cat") == true || prediction.subject == "tabby") { prediction.labels }
            }
            val graph = File(root, "u2netp.onnx")
            val black = Tensor(2, longArrayOf(1, 320, 320, 3), ByteArray(320 * 320 * 3))
            val mask = Stage.withModel("u2netp", graph, admission = host) {
                val model = it.prepareForeground()
                val sample = model.segmentAligned(source.input())
                check(sample.canvas.shape.contentEquals(longArrayOf(1, 320, 320, 3)))
                check(sample.canvas.data.take(960).all { byte -> byte.toInt() == 0 })
                check(sample.mask.shape.contentEquals(longArrayOf(1, 1, 320, 320)))
                model.segment(black)
            }
            Stage.withModel("u2netp", graph, admission = host) { model ->
                val tensors = model.prepareTensors(contract = "pkg.nxrt.foreground")
                val dynamic = tensors.run(mapOf("rgb" to black), listOf("mask")).getValue("mask")
                check(mask.toFloatArray().contentEquals(dynamic.toFloatArray()))
            }
            check(mask.shape.contentEquals(longArrayOf(1, 1, 320, 320)))
            check(mask.toFloatArray().all { it in 0f..1f })
            val pattern = run("kolam", mapOf("noise" to zeros(1, 100)), "picture")
            check(pattern.shape.contentEquals(longArrayOf(1, 64, 64)))
            fun ids(vararg values: Long) = Tensor.longs(longArrayOf(1, values.size.toLong()), values)
            val text = mapOf("input_ids" to ids(1, 2, 3), "attention_mask" to ids(1, 1, 1))
            val logits = Stage.withModel("mnli", File(root, "mnli.onnx"), admission = host,
                sidecar = File(root, "pair.json") to "pair.json") {
                it.prepareTensors().run(text + ("token_type_ids" to ids(0, 0, 1)), listOf("logits")).getValue("logits")
            }
            check(logits.toFloatArray().all { it.isFinite() })
            check(logits.shape.contentEquals(longArrayOf(1, 3)))
            val waveform = Stage.withModel("mms", File(root, "mms.onnx"), admission = host,
                sidecar = File(root, "vocab.json") to "vocab.json") {
                it.prepareSynthesis().synthesize("HelLo, world!")
            }
            check(waveform.sampleRate == 16000)
            check(voicePcm(waveform.samples, waveform.sampleRate).isNotEmpty())
        }
    }

    @Test fun packagePhoto() = checkPackagePhoto("photo")

    @Test fun packageClassIds() = checkPackagePhoto("unlabeled")

    private fun checkPackagePhoto(entry: String) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("visionUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Vision fixture", substring = true)
        tap("Inspect model")
        tap("Photo workflow · $entry · pkg.nxrt.classification")
        ui.onNodeWithText("Photo workflow · tensor_only · pkg.nxrt.classification").assertDoesNotExist()
        tap("Try sample photo")
        ui.waitUntil(10000) {
            val expected = if (entry == "unlabeled") hasText("Class ", substring = true)
                else hasText("cat", substring = true) or hasText("tabby", substring = true)
            ui.onAllNodes(hasTestTag("photoLabels") and expected).fetchSemanticsNodes().isNotEmpty()
        }
        if (entry == "unlabeled") {
            ui.onNodeWithText("This model provides class IDs without labels.").assertExists()
            ui.onNodeWithText("Keep text for another tool").assertDoesNotExist()
        } else {
            ui.onNodeWithText("Keep text for another tool").assertExists()
        }
    }

    @Test fun exploreInterfaces() = runBlocking {
        val directory = File(InstrumentationRegistry.getInstrumentation().targetContext.cacheDir, "explore-fixtures")
        assumeTrue(directory.isDirectory)
        val cases = mapOf(
            "mobilenet" to Scene.Photo, "u2netp" to Scene.Segment, "seed" to Scene.Art, "claim" to Scene.Decision,
            "voice" to Scene.Voice, "ctc" to Scene.Transcribe, "transducer" to Scene.Captions
        )
        for ((name, expected) in cases) {
            val file = File(directory, "$name.nxrtpackage")
            val report = ai.nxrt.Model.withInspected(file.absolutePath, 512L shl 20) { it.workflowReport }
            val scenes = Scene.entries.filter { scene -> report.inputInterfaces.any { scene.presents(it) } }
            check(scenes == listOf(expected)) { "$name mapped to $scenes. ${report.summary}" }
            check(report.generationChoices.isEmpty())
        }
    }

    @Test fun how2SignDecode() = runBlocking {
        compareClips("how2sign-decode", 8, listOf("frames.rgb" to "tokens.i64"))
    }

    @Test fun how2SignSentences() = runBlocking {
        compareClips("how2sign-sentences", 32, List(12) { "$it.rgb" to "$it.i64" })
    }

    private suspend fun compareClips(name: String, frames: Long, cases: List<Pair<String, String>>) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("how2sign") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, name)
        val shape = longArrayOf(1, 17)
        ai.nxrt.Model.withInspected(File(root, "workflow").absolutePath, maxLoadBytes = 550_000_000) { owner ->
            val model = owner.prepareTensors(entry = "translate")
            for ((index, files) in cases.withIndex()) {
                val rgb = Tensor(2, longArrayOf(frames, 128, 128, 3), File(root, files.first).readBytes())
                val expected = Tensor(7, shape, File(root, files.second).readBytes()).toLongArray()
                val start = android.os.SystemClock.elapsedRealtime()
                val result = model.run(mapOf("rgb" to rgb), listOf("tokens")).getValue("tokens")
                val actual = result.toLongArray()
                val ms = android.os.SystemClock.elapsedRealtime() - start
                android.util.Log.i("NXRTTest", "How2Sign clip $index inference $ms ms")
                assertArrayEquals(shape, result.shape)
                assertTrue("Token mismatch on clip $index", expected.contentEquals(actual))
            }
        }
    }

    @Test fun how2SignFrontend() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("how2sign") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "how2sign-fixtures")
        val rgb = Tensor(2, longArrayOf(8, 128, 128, 3), File(root, "frames.rgb").readBytes())
        val shape = longArrayOf(1, 3, 1024)
        val expected = Tensor(1, shape, File(root, "expected.f32").readBytes()).toFloatArray()
        ai.nxrt.Model.withInspected(File(root, "workflow").absolutePath, maxLoadBytes = 100_000_000) { owner ->
            val model = owner.prepareTensors(entry = "encode")
            val result = model.run(mapOf("rgb" to rgb), listOf("embeddings")).getValue("embeddings")
            assertTrue(result.shape.contentEquals(shape))
            val actual = result.toFloatArray()
            assertEquals(expected.size, actual.size)
            val maximum = actual.indices.maxOf { kotlin.math.abs(actual[it] - expected[it]) }
            android.util.Log.i("NXRTTest", "How2Sign maximum absolute error $maximum")
            assertTrue("Maximum absolute error $maximum", maximum < 0.001f)
        }
    }

    @Test fun semanticPackage() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("semantic") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "semantic-fixtures")
        val photo = context.photo(android.net.Uri.fromFile(File(root, "rotated.png")), crop = null)
        val rgb = photo.input()
        assertTrue(File(root, "source.rgb").readBytes().contentEquals(rgb.data))
        val expected = File(root, "reference.u8").readBytes().map { it.toLong() and 255L }
        val path = File(root, "segformer.nxrtpackage")
        ai.nxrt.Model.withInspected(path.absolutePath, maxLoadBytes = 20_000_000) { owner ->
            val item = owner.workflowReport.inputInterfaces.single { it.imageTask == ai.nxrt.Model.ImageTask.SEMANTIC_SEGMENTATION }
            val model = owner.prepareSemanticSegmentation(item.entry)
            val classes = model.segment(rgb)
            val actual = classes.toLongArray()
            assertTrue(classes.shape.contentEquals(longArrayOf(1, 128, 192)))
            assertEquals(expected.size, actual.size)
            val result = renderSemantic(photo, classes, model.capability)
            assertTrue(result.legend.any { it.label == "sky" })
            val colors = result.legend.associate { it.label to it.color }
            assertTrue(actual.indices.all { i ->
                val x = i % photo.width
                val y = i / photo.width
                val label = model.capability.labels[actual[i].toInt()]
                val mask = result.mask.getPixel(x, y)
                val pixel = photo.getPixel(x, y)
                val overlay = result.overlay.getPixel(x, y)
                mask == colors[label] && (0..16 step 8).all { shift ->
                    fun channel(p: Int) = (p ushr shift) and 255
                    channel(overlay) == (channel(pixel) + channel(mask)) / 2
                }
            })
            val correct = expected.indices.count { actual[it] == expected[it] }
            android.util.Log.i("Semantic", "Agreement $correct/${expected.size}")
            assertTrue(correct * 100 >= expected.size * 99)
            for (id in expected.toSet()) {
                val intersection = expected.indices.count { actual[it] == id && expected[it] == id }
                val union = expected.indices.count { actual[it] == id || expected[it] == id }
                val label = model.capability.labels[id.toInt()]
                android.util.Log.i("Semantic", "IoU $label $intersection/$union")
                assertTrue(label, intersection * 100 >= union * 95)
            }
        }
    }

    @Test fun packageVision() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("vision") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(context.cacheDir, "vision-fixtures")
        val photo = context.photo(null, crop = null)
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            for (name in listOf("mobilenet", "u2netp")) {
                val path = File(root, "$name.nxrtpackage")
                val item = ai.nxrt.Model.withInspected(path.absolutePath, 20000000L, host) { model ->
                    if (name == "mobilenet") {
                        val raw = model.descriptors.single { it.entry == "tensor_only" }
                        assertEquals("needs_preparation", raw.status)
                        assertNull(raw.imageTask)
                    }
                    val images = model.descriptors.filter { it.imageTask != null }
                    if (name == "mobilenet") {
                        val ids = images.single { it.entry == "unlabeled" }
                        assertFalse(ids.hasClassLabels)
                        val classifier = model.prepareClassifier(ids.entry)
                        val result = classifier.classifyImage(photo.input())
                        assertTrue(result.labels.isEmpty())
                        val (preview, prediction) = classifier.predict(photo)
                        assertNull(prediction.subject)
                        assertTrue(prediction.labels.startsWith("Class ${result.ranking.indices.first()} ·"))
                        assertEquals(224, preview.width)
                    }
                    assertEquals(if (name == "mobilenet") 2 else 1, images.size)
                    images.single { it.entry == "photo" }
                }
                assertEquals("photo", item.entry)
                val source = VisionSource.Package({ path }, item.entry, 20000000L)
                when (checkNotNull(item.imageTask)) {
                    ai.nxrt.Model.ImageTask.CLASSIFICATION -> context.withClassifier(source, host) {
                        assertEquals("mobilenet", name)
                        val (preview, prediction) = it.predict(photo)
                        assertEquals(224, preview.width)
                        check(prediction.subject?.contains("cat") == true || prediction.subject == "tabby") { prediction.labels }
                    }
                    ai.nxrt.Model.ImageTask.PROMPTABLE_SEGMENTATION, ai.nxrt.Model.ImageTask.SEMANTIC_SEGMENTATION -> error("Unexpected class map fixture")
                    ai.nxrt.Model.ImageTask.FOREGROUND -> {
                        assertEquals("u2netp", name)
                        val result = segment(photo, source, host)
                        assertEquals(320, result.mask.width)
                        assertTrue(result.percent in 1..99)
                    }
                }
            }
        }
    }

    @Test fun ambiguousCaptions() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("multiple") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(context.cacheDir, "multiple.nxrtpackage")
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            runBlocking {
                ai.nxrt.Model.withInspected(file.absolutePath, 1024L * 1024 * 1024, host) { model ->
                    val error = runCatching {
                        model.withUtterances(sampleRate = 16000, maxSamples = 960000) { _, _ -> }
                    }.exceptionOrNull()
                    check(error?.message?.contains("2 utterance interfaces") == true) { "Unexpected result: $error" }
                    assertNull(model.captionInterface())
                    checkNotNull(model.captionInterface("alternate")?.utterances)
                    model.withUtterances("alternate", 16000, 960000) { _, _ -> }
                }
            }
        }
    }

    @Test fun namedSpeech() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("paired") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(context.cacheDir, "paired.nxrtpackage")
        val limit = 1024L * 1024 * 1024
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            runBlocking {
                ai.nxrt.Model.withInspected(file.absolutePath, limit, host) { model ->
                    check(model.speech == null)
                    assertEquals("live", model.captionInterface()?.entry)
                    assertNull(model.captionInterface("listen"))
                    val policy = checkNotNull(model.captionInterface("live")?.utterances)
                    assertEquals("listen", policy.recognizer)
                    assertNull(policy.requiredSamples(model.descriptors.filter { it.entry != "listen" }))
                    assertEquals(model.descriptors.single { it.entry == "listen" }.speech?.windowSamples,
                        policy.requiredSamples(model.descriptors))
                    val missing = runCatching { model.withUtterances("missing", 16000, 960000) { _, _ -> } }.exceptionOrNull()
                    check(missing?.message?.contains("missing") == true)
                    val limited = runCatching { model.withUtterances("live", 16000, 240000) { _, _ -> } }.exceptionOrNull()
                    check(limited?.message?.contains("maxSamples") == true)
                    check(runCatching { policy.open(16000, 239999).close() }.isFailure)
                    policy.open(16000, 240000).use { segment ->
                        assertEquals(800, segment.packetLimit)
                        val voice = FloatArray(800) { 0.2f }
                        repeat(19) { assertNull(segment.push(voice)) }
                        val draft = checkNotNull(segment.push(voice))
                        assertFalse(draft.final)
                        assertEquals(16000L, draft.endExclusive)
                        assertTrue(checkNotNull(segment.finish()).final)
                    }
                    check(model.speechCapability("first")?.defaultMode == "clean")
                    check(model.speechCapability("missing") == null && model.speechCapability("live") == null)
                    val profile = checkNotNull(model.speechCapability("listen"))
                    check(profile.defaultMode == "verbatim")
                    check(!profile.options(16000).resample)
                    val options = profile.options(48000)
                    check(options.resample && options.sampleRate == 48000 && options.maxWindowSamples == profile.windowSamples)
                    val failure = runCatching { model.prepareSpeech("missing-speech") }.exceptionOrNull()
                    check(failure?.message?.contains("missing-speech") == true) { "Unexpected result: $failure" }
                }
                val text = context.transcribePackage(file, null, host, limit, language = "en", timing = true, entry = "listen")
                check(text.contains("brother", ignoreCase = true) && " s]" in text) { text }
                val packets = kotlinx.coroutines.flow.flow {
                    val samples = context.waveform(null).toFloatArray()
                    for (i in samples.indices step 417) emit(samples.copyOfRange(i, minOf(i + 417, samples.size)))
                }
                ai.nxrt.Model.withInspected(file.absolutePath, limit, host) { model ->
                    model.withUtterances(sampleRate = 16000, maxSamples = 960000) { speech, segment ->
                        val updates = mutableListOf<ai.nxrt.Utterances.Caption>()
                        segment.transcribe(packets, speech, language = "en") { updates.add(it) }
                        val first = updates.first()
                        val last = updates.last()
                        assertFalse(first.final)
                        assertTrue(first.window.units.isNullOrEmpty())
                        assertEquals(first.start, last.start)
                        assertTrue(last.final)
                        assertEquals(1, updates.count { it.final })
                        assertFalse(last.window.units.isNullOrEmpty())
                        assertTrue(last.window.transcript.contains("brother", ignoreCase = true))
                        val policy = checkNotNull(model.captionInterface("live")?.utterances)
                        policy.open(16000, 960000).use { interrupted ->
                            val failed = kotlinx.coroutines.flow.flow {
                                emit(FloatArray(12000) { 0.2f })
                                throw java.io.IOException("capture stopped")
                            }
                            val error = runCatching {
                                interrupted.transcribe(failed, speech) { error("Flushed interrupted input") }
                            }.exceptionOrNull()
                            check(error is java.io.IOException && error.message == "capture stopped")
                        }
                    }
                }
                var recent = ""
                val result = recognizePackage(file, host, limit, "en", null, true, packets, "listen") { recent = it }
                assertEquals(text, recent)
                assertEquals(text, result)
            }
        }
    }

    @Test fun packageSpeechSourceRate() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("speech") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(context.cacheDir, "speech.nxrtpackage")
        val audio = File.createTempFile("recording", ".wav", context.cacheDir)
        try {
            val original = runBlocking { context.waveform(null).toFloatArray() }
            // Preserve duration at 48 kHz and pad past the single-send 1 MiB limit.
            val bytes = (original.size * 3 + 4 * 48000) * 2
            val wav = java.nio.ByteBuffer.allocate(44 + bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            wav.put("RIFF".toByteArray()).putInt(36 + bytes).put("WAVEfmt ".toByteArray())
                .putInt(16).putShort(1).putShort(1).putInt(48000).putInt(96000)
                .putShort(2).putShort(16).put("data".toByteArray()).putInt(bytes)
            for (sample in original) repeat(3) { wav.putShort((sample * 32767).toInt().toShort()) }
            audio.writeBytes(wav.array())
            val uri = android.net.Uri.fromFile(audio)
            ai.nxrt.ConcurrencyLimiter(1).use { host ->
                runBlocking {
                    try {
                        context.waveform(uri)
                        fail("Fixed-rate tensors cannot accept 48 kHz")
                    } catch (error: IllegalArgumentException) {
                        assertTrue(error.message.orEmpty().contains("16 kHz"))
                    }
                    val text = context.transcribePackage(file, uri, host, 1L shl 30, language = "en", timing = true)
                    assertTrue(text, text.contains("brother", ignoreCase = true) && " s]" in text)
                }
            }
        } finally {
            audio.delete()
        }
    }

    @Test fun packageSpeech() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("speech") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(context.cacheDir, "speech.nxrtpackage")
        val limit = 1024L * 1024 * 1024
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            val capability = ai.nxrt.Model.inspect(file.absolutePath, limit, host).use { model ->
                check(model.speech?.sampleRate == 16000)
                checkNotNull(model.speech)
            }
            val plain = runBlocking { context.transcribePackage(file, null, host, limit) }
            check(plain.contains("brother", ignoreCase = true) && " s]" !in plain) { plain }
            val text = runBlocking {
                context.transcribePackage(file, null, host, limit, language = "en", mode = capability.defaultMode, timing = true)
            }
            check(" s]" in text) { text }
            runBlocking {
                val samples = context.waveform(null).toFloatArray()
                var cursor = 0
                val packets = captureBlocks { buffer, offset, size ->
                    val n = minOf(size, 417, samples.size - cursor)
                    samples.copyInto(buffer, offset, cursor, cursor + n)
                    cursor += n
                    n
                }.captionQueue(128)
                var recent = ""
                val result = recognizePackage(file, host, limit, "en", null, true, packets) { recent = it }
                assertEquals(text, recent)
                assertEquals(text, result)

                // Hold the source open until a complete window has reached the UI.
                val published = kotlinx.coroutines.CompletableDeferred<Unit>()
                val live = kotlinx.coroutines.flow.flow {
                    emit(samples)
                    var remaining = capability.windowSamples - samples.size
                    while (remaining > 0) {
                        val n = minOf(1600, remaining)
                        emit(FloatArray(n))
                        remaining -= n
                    }
                    kotlinx.coroutines.withTimeout(60000) { published.await() }
                    emit(samples)
                }
                var windows = 0
                recognizePackage(file, host, limit, "en", null, false, live) {
                    assertTrue(it.contains("brother", ignoreCase = true))
                    windows++
                    published.complete(Unit)
                }
                assertEquals(2, windows)
            }
            check(text.contains("brother", ignoreCase = true)) { text }
        }
    }

    @Test fun bundledWorkflow() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        ai.nxrt.ConcurrencyLimiter(1).use { host ->
            context.withNormalizer(host) { model ->
                val plane = 224 * 224
                val means = floatArrayOf(0.485f, 0.456f, 0.406f)
                val scales = floatArrayOf(0.229f, 0.224f, 0.225f)
                for (level in listOf(0, 255)) {
                    val rgb = ai.nxrt.Tensor(2, longArrayOf(1, 224, 224, 3), ByteArray(plane * 3) { level.toByte() })
                    val pixels = model.run(mapOf("rgb" to rgb), listOf("input")).getValue("input")
                    check(pixels.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
                    val data = pixels.toFloatArray()
                    check(data.all { it.isFinite() })
                    for (channel in means.indices) {
                        val expected = (level / 255f - means[channel]) / scales[channel]
                        check(kotlin.math.abs(data[channel * plane] - expected) < 1e-5f)
                    }
                }
            }
        }
    }

    private fun waitForCaptions(timeout: Long) {
        ui.waitUntil(timeout) {
            val error = ui.onAllNodesWithTag("model-error").fetchSemanticsNodes().firstOrNull()
            if (error != null) fail(error.config[SemanticsProperties.Text].joinToString { it.text })
            ui.onAllNodesWithText("Captions complete").fetchSemanticsNodes().isNotEmpty()
        }
    }

    private fun waitForText(text: String, timeout: Long = 10000, substring: Boolean = false) {
        ui.waitUntil(timeout) { ui.onAllNodesWithText(text, substring = substring).fetchSemanticsNodes().isNotEmpty() }
    }

    @Suppress("DEPRECATION")
    @Test fun memoryWarning() {
        ui.onNodeWithText("State Lab").performClick()
        waitForText("Step 0 · 3")
        ui.onNodeWithText("Add 2").performScrollTo().performClick()
        waitForText("Step 1 · 5")
        ui.onNodeWithText("Save branch").performScrollTo().performClick()
        waitForText("Saved · Step 1 · 5")
        ui.activityRule.scenario.onActivity {
            it.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN)
        }
        waitForText("Saved · Step 1 · 5")
        val scenario = ui.activityRule.scenario
        repeat(2) { cycle ->
            if (cycle == 1) scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            scenario.onActivity {
                it.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL)
            }
            scenario.recreate()
            scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            waitForText("Inference paused")
            ui.onNodeWithText("State Lab").assertDoesNotExist()
            ui.onNodeWithText("Start fresh").performClick()
            ui.onNodeWithText("State Lab").performClick()
            waitForText("Step 0 · 3")
            ui.onNodeWithText("Restore branch").assertIsNotEnabled()
            ui.onNodeWithText("Subtract 1").performScrollTo().performClick()
            waitForText("Step 1 · 2")
        }
        scenario.recreate()
        waitForText("State Lab")
        ui.onNodeWithText("Inference paused").assertDoesNotExist()
    }

    @Test fun retiredSessionCannotUseReplacementGrant() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val graph = File.createTempFile("retired", ".onnx.textproto", context.cacheDir)
        var pauses = 0
        lateinit var host: PlaygroundHost
        instrumentation.runOnMainSync {
            host = PlaygroundHost(context, paused = false) { pauses++ }
            host.start()
        }
        try {
            context.assets.open("relu.onnx.textproto").use { source ->
                graph.outputStream().use { source.copyTo(it) }
            }
            val inputs = mapOf("X" to ai.nxrt.Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 0f, 2f, 3f)))
            fun run(session: ai.nxrt.Session) = session.run(inputs, listOf("Y")).getValue("Y")
            fun open() = ai.nxrt.Session.open(graph.absolutePath, admission = checkNotNull(host.grant))
            open().use { old ->
                val retained = run(old)
                instrumentation.runOnMainSync {
                    host.memoryWarning()
                    check(host.grant == null && pauses == 1)
                    host.stop()
                    host.start()
                    check(host.grant == null)
                    host.restart()
                }
                open().use { fresh ->
                    val refusal = runCatching { run(old) }.exceptionOrNull()
                    check(refusal is ai.nxrt.NxrtException && refusal.message.orEmpty().contains("admission denied"))
                    check(retained.toFloatArray().contentEquals(floatArrayOf(0f, 0f, 2f, 3f)))
                    check(run(fresh).data.contentEquals(retained.data))
                }
            }
        } finally {
            instrumentation.runOnMainSync { host.stop(); host.retire() }
            graph.delete()
        }
    }

    @Test fun stateLab() {
        fun press(label: String, expected: String) {
            ui.onNodeWithText(label).performScrollTo().performClick()
            waitForText(expected)
        }
        ui.onNodeWithText("State Lab").performClick()
        waitForText("Step 0 · 3")
        press("Add 2", "Step 1 · 5")
        press("Save branch", "Saved · Step 1 · 5")
        press("Add 2", "Step 2 · 7")
        press("Restore branch", "Step 1 · 5")
        press("Subtract 1", "Step 2 · 4")
        press("Reset state", "Step 0 · 3")
        ui.onNodeWithText("Restore branch").assertIsNotEnabled()
        press("KV attention", "Step 0 · Empty")
        press("Append [2, 4]", "Step 1 · 2, 4")
        press("Append [0, 0]", "Step 2 · 1, 2")
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
        waitForText("Step 0 · Empty")
        press("Append [2, 4]", "Step 1 · 2, 4")
        repeat(7) { index ->
            ui.onNodeWithText("Append [0, 0]").performScrollTo().performClick()
            ui.waitUntil(10000) {
                ui.onAllNodesWithText("Step ${index + 2} ·", substring = true).fetchSemanticsNodes().isNotEmpty()
            }
        }
        waitForText("History full. Restore a shorter prefix or reset.")
        press("Reset state", "Step 0 · Empty")
        ui.onNodeWithText("Tensor Lab").performClick()
        ui.onNodeWithText("State Lab").performClick()
        waitForText("Step 0 · 3")
    }

    @Test fun bundledGraph() {
        ui.onNodeWithText("Tensor Lab").performClick()
        waitForText("Output Y", substring = true)
        ui.onNodeWithContentDescription("Y1 = 0.0, Y2 = 0.0, Y3 = 2.0, Y4 = 3.0").assertExists()
    }

    @Test fun adjustableInputs() {
        ui.onNodeWithText("Tensor Lab").performClick()
        waitForText("Output Y", substring = true)
        val slider = ui.onNodeWithContentDescription("Input X1").performScrollTo()
        slider.assert(SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "-1"))
        slider.performSemanticsAction(SemanticsActions.SetProgress) { it(10f) }
        slider.assert(SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "10"))
        ui.onNodeWithText("Output Y", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Run on device").performScrollTo().performSemanticsAction(SemanticsActions.OnClick)
        waitForText("Output Y", substring = true)
        ui.onNodeWithContentDescription("Y1 = 10.0, Y2 = 0.0, Y3 = 2.0, Y4 = 3.0").performScrollTo().assertIsDisplayed()
    }

    @Test fun optionalExamples() {
        val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        val reads = mutableListOf<String>()
        fun read(name: String): String {
            reads += name
            return assets.open(name).bufferedReader().use { it.readText() }
        }
        val story = readExamples(Scene.Story, ::read).demos.single()
        assertEquals(listOf("tiny.json", "tiny_tokenizer.json"), reads)
        assertEquals(2, story.files.size)
        val all = readExamples(null, ::read)
        assertEquals(9, all.demos.size)
        assertTrue(all.unavailable.isEmpty())
        assertEquals(story.identities, all[Scene.Story]?.identities)

        val partial = readExamples(null) { name ->
            when (name) {
                "tiny_tokenizer.json" -> throw java.io.FileNotFoundException(name)
                "cohere.json" -> "invalid"
                "mnli_tokenizer.json" -> read("tiny_tokenizer.json")
                else -> read(name)
            }
        }
        assertEquals(setOf("TinyStories", "Nano", "MobileBERT"), partial.unavailable.toSet())
        assertNull(partial[Scene.Story])
        assertNull(partial[Scene.Captions])
        assertNull(partial[Scene.Decision])
        assertEquals(all[Scene.Photo]?.identities, partial[Scene.Photo]?.identities)
        assertEquals(6, partial.demos.size)
        val incomplete = readExamples(Scene.Captions) { name ->
            org.json.JSONArray(read(name)).apply { remove(0) }.toString()
        }
        assertTrue(incomplete.demos.isEmpty())
        assertEquals(listOf("Nano"), incomplete.unavailable)
        assertTrue(readExamples(Scene.Art) { throw java.io.FileNotFoundException(it) }.demos.isEmpty())
        val cancelled = runCatching { readExamples(null) { throw kotlinx.coroutines.CancellationException() } }
        assertTrue(cancelled.exceptionOrNull() is kotlinx.coroutines.CancellationException)
    }

    @Test fun exploreBeforeDownloading() {
        ui.onNodeWithContentDescription("Handwriting area").assertDoesNotExist()
        for (scene in Scene.entries) {
            ui.onNode(hasText(scene.title) and hasClickAction()).assertExists()
        }
        tap("Recognize digits")
        waitForText("Use sample 1")
        ui.onNodeWithContentDescription("Handwriting area").assertExists()
        ui.onNodeWithText("Use sample 1").performScrollTo().performClick()
        ui.onNodeWithContentDescription("Handwriting area").assert(
            SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "Drawing present"))
        ui.onNodeWithText("Clear").performScrollTo().performClick()
        ui.onNodeWithContentDescription("Handwriting area").assert(
            SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "Empty"))
        ui.onNodeWithText("‹ Back").performClick()
        tap("Live captions")
        waitForText("Set model limit to 1024 MiB")
        ui.onNodeWithText("Download MMS voice").assertDoesNotExist()
        val download = ui.onNodeWithText("Download Nano")
        if (ui.onAllNodesWithText("Download Nano").fetchSemanticsNodes().isNotEmpty()) {
            download.assertIsNotEnabled()
            tap("Set model limit to 1024 MiB")
            download.assertIsEnabled()
        }
        ui.onNodeWithText("‹ Back").performClick()
        ui.onNodeWithText("Models").performClick()
        waitForText("Model limit · 64 MiB")
    }

    @Test fun downloadAndRecognize() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        val phase = InstrumentationRegistry.getArguments().getString("digitPhase")
        require(phase == null || phase == "install" || phase == "reopen")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val marker = File(context.cacheDir, "digit-test-root")
        fun root() = ai.nxrt.ModelStore.roots(context.noBackupFilesDir).single()
        val download = "Download from Hugging Face"
        if (phase == "reopen") {
            check(marker.readText() == root().name)
            ui.onNodeWithText("Models").performClick()
            waitForText("Library (1)")
            waitForText("mnist-12.onnx ·", substring = true)
            ui.onNodeWithText("Explore").performClick()
        }
        tap("Recognize digits")
        if (phase != "reopen") {
            ui.waitUntil(10000) {
                ui.onAllNodesWithText(download).fetchSemanticsNodes().isNotEmpty() ||
                    ui.onAllNodesWithText("Delete model").fetchSemanticsNodes().isNotEmpty()
            }
            assumeTrue("Preserve an existing installation", ui.onAllNodesWithText("Delete model").fetchSemanticsNodes().isEmpty())
            ui.onNodeWithText(download).performScrollTo().performClick()
            waitForText("Recognize", 45000)
        }
        for (pass in 0..1) {
            if (pass == 0 && phase == "reopen") continue
            if (pass != 0 && phase == null) ui.activityRule.scenario.recreate()
            waitForText("Recognize")
            val canvas = ui.onNodeWithContentDescription("Handwriting area")
            if (pass == 0) {
                canvas.performScrollTo().performTouchInput {
                    swipe(Offset(width * 0.515f, height * 0.16f), Offset(width * 0.515f, height * 0.84f))
                }
            } else {
                ui.onNodeWithText("Use sample 1").performScrollTo().performSemanticsAction(SemanticsActions.OnClick)
            }
            canvas.assert(SemanticsMatcher.expectValue(SemanticsProperties.StateDescription, "Drawing present"))
            ui.onNodeWithText("Recognize").performScrollTo().performClick()
            waitForText("Prediction  1")
            waitForText("Top predictions")
            if (phase == "install") {
                marker.writeText(root().name)
                return
            }
        }
        ui.onNodeWithText("Delete model").performScrollTo().performClick()
        ui.onNodeWithText("Remove download").performClick()
        waitForText(download)
        if (phase == "reopen") {
            check(ai.nxrt.ModelStore.roots(context.noBackupFilesDir).isEmpty())
            check(marker.delete())
        }
    }

    private fun removeExample(download: String) {
        val action = hasText("Delete from Models") and isEnabled()
        ui.waitUntil(10000) { ui.onAllNodes(action).fetchSemanticsNodes().isNotEmpty() }
        val remove = ui.onNode(action)
        // The result summary can reflow while Compose finishes the first scroll.
        ui.waitUntil(10000) { remove.performScrollTo().isDisplayed() }
        remove.assertIsDisplayed().performSemanticsAction(SemanticsActions.OnClick)
        waitForText(download)
    }

    @Test fun mobileNetReplay() {
        openEmptyCatalog("Download MobileNetV2")
        tap("Download MobileNetV2")
        tap("Inspect model")
        tap("Compare 5 runs with CPU")
        waitForText("Replay · mobilenet-zero-v1", 120000, substring = true)
        removeExample("Download MobileNetV2")
    }

    @Test fun cohereCaptions() = checkCaptions("Download Nano", "lamps", "Final ·")

    @Test fun multilingualCaptions() = checkCaptions("Download Starling", "LIGHT", "100 steps")

    private fun checkCaptions(download: String, english: String, finalMetric: String) {
        openEmptyCatalog(download)
        ui.onNodeWithText(download).assertIsNotEnabled()
        tap("Model limit · 64 MiB")
        ui.onNodeWithText("1024 MiB").performClick()
        tap(download)
        waitForText("Stream three languages", 300000)
        tap("Stream three languages")
        waitForText("研究", 90000, substring = true)
        ui.onNodeWithText("Finish captions").assertExists()
        ui.onNodeWithText("Compute RTF", substring = true).assertExists()
        waitForCaptions(150000)
        if (download == "Download Nano") {
            tap("Word & token timestamps")
            ui.onNode(hasText("lamps", substring = true) and hasText("00:", substring = true)).assertExists()
            tap("Word & token timestamps")
        }
        ui.onNodeWithText(finalMetric, substring = true).assertExists()
        ui.onNode(hasText("研究", substring = true) and hasText(english, substring = true) and
            hasText("看板", substring = true)).assertExists()
        tap("Stream three languages")
        waitForText("Finish captions", 90000)
        tap("Finish captions")
        waitForText("Stream three languages", 30000)
        ui.onNodeWithText("看板", substring = true).assertDoesNotExist()
        if (download == "Download Starling") ui.onNodeWithText(finalMetric, substring = true).assertDoesNotExist()
        removeExample(download)
    }

    @Test fun liveEntry() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("pairedUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Paired fixture", substring = true)
        tap("Model limit · 64 MiB")
        ui.onNodeWithText("1024 MiB").performClick()
        tap("Inspect model")
        tap("Live transcription · live")
        tap("Stream sample")
        waitForCaptions(60000)
        waitForText("Final · Compute RTF", substring = true)
        ui.onNodeWithText("brother", substring = true, ignoreCase = true).assertExists()
        tap("Word & token timestamps")
        waitForText("00:00.", substring = true)
    }

    @Test fun pairedEntry() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("pairedUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Paired fixture", substring = true)
        tap("Model limit · 64 MiB")
        ui.onNodeWithText("1024 MiB").performClick()
        tap("Inspect model")
        waitForText("Package transcription · first")
        tap("Package transcription · listen")
        waitForText("Mode · Default · verbatim")
        tap("Request timestamps")
        tap("Transcribe bundled WAV")
        waitForText(" s]", 60000, substring = true)
        ui.onNodeWithText("brother", substring = true, ignoreCase = true).assertExists()
    }

    @Test fun packageTransducer() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("trUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Transducer fixture", substring = true)
        tap("Model limit · 64 MiB")
        ui.onNodeWithText("1024 MiB").performClick()
        tap("Inspect model")
        runTransducer()
    }

    private fun exploreLargePackage(scene: String, title: String, size: Int) {
        tap(scene)
        tap("Use installed package")
        waitForText(title, substring = true)
        ui.onNodeWithText(title, substring = true).performClick()
        waitForText("Inspect with 64 MiB limit")
        ui.onNodeWithText("Package details").assertDoesNotExist()
        tap("Inspect with $size MiB limit")
        waitForText("Package details")
        ui.onNodeWithText("Model limit · $size MiB").assertExists()
    }

    @Test fun exploreTransducer() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("trUI") == "true")
        exploreLargePackage("Live captions", "00 Transducer fixture", 1024)
        runTransducer()
    }

    private fun runTransducer() {
        waitForText("Streaming transducer · first")
        tap("Streaming transducer · listen")
        tap("Stream sample")
        waitForCaptions(60000)
        waitForText("BROTHER", substring = true)
        waitForText("Compute RTF", substring = true)
    }

    @Test fun packageCTC() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("ctcUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 CTC fixture", substring = true)
        tap("Inspect model")
        tap("CTC transcription · listen")
        waitForText("32640 samples", substring = true)
        tap("Transcribe sample")
        waitForText("where is my brother now", 30000)
        tap("Stream sample")
        waitForText("Final · 2040 ms", 30000)
        ui.onNodeWithText("where is my brother now").assertExists()
        ui.onNodeWithText("Draft ·", substring = true).assertDoesNotExist()
    }

    @Test fun packageSampling() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("seedUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Seed fixture", substring = true)
        tap("Inspect model")
        runSampler()
    }

    @Test fun exploreSampling() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("seedUI") == "true")
        tap("Generate art")
        tap("Use installed package")
        waitForText("00 Seed fixture", substring = true)
        ui.onNodeWithText("00 Seed fixture", substring = true).performClick()
        runSampler()
    }

    private fun runSampler() {
        tap("Seeded sampling · draw")
        val seed = ui.onNodeWithTag("sampleSeed")
        val run = ui.onNodeWithText("Run sampler")
        for (invalid in listOf("0", "2147483647", "-1", "abc")) {
            seed.performScrollTo().performTextReplacement(invalid)
            run.assertIsNotEnabled()
        }
        seed.performTextReplacement("1")
        tap("Run sampler")
        waitForText("Seed 1 · [1, 64, 64]", substring = true)
        val preview = ui.onNodeWithTag("samplePreview")
        val first = preview.fetchSemanticsNode().config[SemanticsProperties.Text].single().text
        ui.onNodeWithText("bright pixels", substring = true).assertDoesNotExist()
        tap("View as grayscale")
        waitForText("Seed 1 · 1738 bright pixels")
        tap("Next seed")
        waitForText("Seed 2 · 1736 bright pixels")
        tap("Previous seed")
        waitForText("Seed 1 · 1738 bright pixels")
        preview.assertTextEquals(first)
    }

    @Test fun packageEntailment() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("claimUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Claim fixture", substring = true)
        tap("Inspect model")
        tap("Text entailment · verify")
        waitForText("64 UTF-8 bytes per text · 48 tokens", substring = true)
        val input = ui.onNodeWithTag("claimPremise")
        val claims = ui.onNodeWithTag("claimCandidates")
        val check = ui.onNodeWithText("Check claim")
        check.assertIsNotEnabled()
        input.performScrollTo().performTextReplacement("语".repeat(22))
        claims.performScrollTo().performTextReplacement("The dog is sleeping.")
        check.assertIsNotEnabled()
        input.performScrollTo().performTextReplacement("The dog is asleep.")
        tap("Check claim")
        waitForText("Contradicts", 30000, substring = true)
        claims.performScrollTo().performTextReplacement("The dog is sleeping.\nThe dog is awake.")
        ui.onNodeWithTag("claimResult").assertDoesNotExist()
        tap("Rank claims")
        ui.waitUntil(30000) { ui.onAllNodesWithTag("claimResult").fetchSemanticsNodes().isNotEmpty() }
        val result = ui.onNodeWithTag("claimResult").fetchSemanticsNode().config[SemanticsProperties.Text].single().text
        assertTrue(result, result.lines().first().contains("sleeping") && result.lines().last().contains("awake"))
    }

    @Test fun packageSynthesis() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Voice fixture", substring = true)
        tap("Model limit · 64 MiB")
        ui.onNodeWithText("256 MiB").performClick()
        tap("Inspect model")
        runVoice()
    }

    @Test fun exploreSynthesis() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceUI") == "true")
        exploreLargePackage("Text to speech", "00 Voice fixture", 256)
        runVoice()
    }

    private fun runVoice() {
        tap("Speech synthesis · narrate")
        val input = ui.onNodeWithTag("synthesisInput")
        val run = ui.onNodeWithText("Synthesize speech")
        run.assertIsNotEnabled()
        input.performScrollTo().performTextReplacement("语".repeat(9))
        waitForText("27 / 24 UTF-8 bytes", substring = true)
        run.assertIsNotEnabled()
        input.performTextReplacement("Hello world")
        waitForText("11 / 24 UTF-8 bytes", substring = true)
        tap("Synthesize speech")
        waitForText("16 kHz mono", 45000, substring = true)
        ui.onNodeWithText("Play speech").assertExists()
    }

    @Test fun synthesis() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("Download MMS voice")
        ui.onNodeWithText("Download MMS voice").assertIsNotEnabled()
        ui.onNodeWithText("Model limit · 64 MiB").performScrollTo().performClick()
        ui.onNodeWithText("256 MiB").performClick()
        ui.onNodeWithText("Download MMS voice").performScrollTo().performClick()
        waitForText("Synthesize speech", 180000)
        ui.onNodeWithText("Synthesize speech").performScrollTo().performClick()
        waitForText("16 kHz mono", 90000, substring = true)
        ui.onNodeWithText("Play speech").assertExists()
        if (InstrumentationRegistry.getArguments().getString("playSpeech") == "true") {
            ui.onNodeWithText("Play speech").performScrollTo().performClick()
            waitForText("Stop playback")
            ui.onNodeWithText("Stop playback").performScrollTo().performClick()
            waitForText("Play speech")
            ui.waitUntil(10000) { ui.onAllNodes(hasText("Play speech") and isEnabled()).fetchSemanticsNodes().isNotEmpty() }
            ui.onNodeWithText("Play speech").performScrollTo().performClick()
            waitForText("Stop playback")
            waitForText("Play speech", 35000)
            ui.onNodeWithText("Audio playback stalled", substring = true).assertDoesNotExist()
        }
        removeExample("Download MMS voice")
    }

    @Test fun decision() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("Download MobileBERT")
        ui.onNodeWithText("Download MobileBERT").performScrollTo().performClick()
        waitForText("Analyze ticket", 120000)
        for (team in listOf("Billing", "Technical")) {
            ui.onNodeWithText("Analyze ticket").performScrollTo().performClick()
            waitForText("Suggested team · $team", 60000)
            ui.onNodeWithText("Claim support · ", substring = true).assertExists()
            ui.onNodeWithText("Switch example").performScrollTo().performClick()
            ui.onNodeWithText("Suggested team · $team").assertDoesNotExist()
        }
        removeExample("Download MobileBERT")
    }

    @Test fun kolam() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("Download Kolam Kala")
        ui.onNodeWithText("Download Kolam Kala").performScrollTo().performClick()
        waitForText("Generate pattern", 90000)
        fun draw(button: String, expected: String) {
            ui.onNodeWithText(button).performScrollTo().performClick()
            waitForText(expected)
            ui.onNodeWithContentDescription("Generated kolam").assertExists()
        }
        draw("Generate pattern", "Seed 1 · 1738 bright pixels")
        draw("Next pattern", "Seed 2 · 1736 bright pixels")
        draw("Previous pattern", "Seed 1 · 1738 bright pixels")
        removeExample("Download Kolam Kala")
    }

    @Test fun segment() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("Download U²-Net")
        ui.onNodeWithText("Download U²-Net").performScrollTo().performClick()
        waitForText("Segment sample", 90000)
        ui.onNodeWithText("Segment sample").performScrollTo().performClick()
        waitForText("Foreground · ", 60000, substring = true)
        val label = ui.onNodeWithText("Foreground · ", substring = true).fetchSemanticsNode().config[SemanticsProperties.Text].first().text
        check(label.substringAfter("· ").substringBefore("%").toInt() in 30..50) { label }
        ui.onNodeWithText("Show mask").performScrollTo().performClick()
        ui.onNodeWithContentDescription("Mask").assertExists()
        removeExample("Download U²-Net")
    }

    @Test fun storyCompanions() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(ai.nxrt.ModelStore.roots(context.noBackupFilesDir).isEmpty())
        ui.onNodeWithText("Models").performClick()
        waitForText("Check Hub file")
        ui.onNode(hasSetTextAction()).performTextReplacement(
            "https://huggingface.co/onnx-community/TinyStories-1M-ONNX/blob/b873615e9ceb8f2cdb6c14a90641c99052fa4a7f/onnx/model_quantized.onnx")
        tap("Check Hub file")
        tap("Install model")
        waitForText("Library (1)", 60000)
        ui.onNodeWithText("Story limit", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Explore").performClick()
        tap("Write a story")
        tap("Download TinyStories")
        tap("Generate story")
        waitForText("Once upon a time, there was a little girl", 45000, substring = true)
        ui.onNodeWithText("Models").performClick()
        waitForText("Library (2)")
        val selections = ai.nxrt.ModelStore.roots(context.noBackupFilesDir).map {
            checkNotNull(ai.nxrt.HubSelection.installed(it, 64L * 1024 * 1024)).identities
        }
        check(selections.map { it.size }.sorted() == listOf(1, 2))
        check(selections.first().first() == selections.last().first())
        ui.onNodeWithText("Library (2)").performClick()
        ui.onAllNodesWithText("2 files · 16002498 bytes", substring = true).onLast().performClick()
        waitForText("Story limit", substring = true)
        tap("Delete from Models")
        waitForText("Library (1)")
        ui.onNodeWithText("Story limit", substring = true).assertDoesNotExist()
        tap("Delete from Models")
        waitForText("Check Hub file")
    }

    @Test fun stories() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        val phase = InstrumentationRegistry.getArguments().getString("storyPhase")
        require(phase == null || phase == "install" || phase == "reopen")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val marker = File(context.cacheDir, "story-test-root")
        fun root() = ai.nxrt.ModelStore.roots(context.noBackupFilesDir).single()
        ui.onNodeWithText("Models").performClick()
        if (phase == "reopen") {
            check(marker.readText() == root().name)
            waitForText("Library (1)")
        } else {
            ui.waitUntil(10000) {
                ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                    ui.onAllNodesWithText("Download TinyStories").fetchSemanticsNodes().isNotEmpty()
            }
            assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
            tap("Download TinyStories")
            waitForText("Generate story", 90000)
            if (phase == "install") {
                marker.writeText(root().name)
                return
            }
        }
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Story limit · 95 rows", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Generate story").performScrollTo().performClick()
        ui.waitUntil(45000) {
            ui.onAllNodes(hasText("Once upon a time, there was a little girl", substring = true))
                .fetchSemanticsNodes().isNotEmpty()
        }
        ui.waitUntil(45000) {
            ui.onAllNodesWithText("Prefill run", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Token gap median", substring = true).assertExists()
        ui.onNodeWithText("Logical feedback · 35 rows · 143360 B", substring = true).assertExists()
        tap("sample")
        ui.onNodeWithText("Token gap median", substring = true).assertDoesNotExist()
        tap("Generate story")
        waitForText("Token gap median", 45000, substring = true)
        ui.onNodeWithText("✓ sample").assertExists()
        removeExample("Download TinyStories")
        if (phase == "reopen") check(marker.delete())
    }

    @Test fun recoveredSpeech() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("recovery") == "offline")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val root = context.noBackupFilesDir.listFiles()!!.single { it.name.startsWith("ModelLab-") }
        val descriptor = context.assets.open("nemo.json").bufferedReader().use { it.readText() }
        check(File(root, "hub.json").readText() == descriptor)
        check(File(root, "recovery-test").readText() == InstrumentationRegistry.getArguments().getString("recoveryId"))
        ui.onNodeWithText("Models").performClick()
        transcribeAndRemove()
    }

    @Test fun mediaInputs() {
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Add RGB preprocessing").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        fun tap(title: String) {
            val action = hasText(title) and isEnabled() and hasClickAction()
            ui.waitUntil(15000) { ui.onAllNodes(action).fetchSemanticsNodes().size == 1 }
            ui.onNode(action).performScrollTo().performClick()
        }
        fun run(graph: String, sample: String, shape: String, output: String) {
            tap(graph)
            tap("Inspect model")
            tap("Use media input")
            tap(sample)
            waitForText("Media attached · " + shape)
            tap("Run locally")
            ui.waitUntil(30000) { ui.onAllNodesWithText(output, substring = true).fetchSemanticsNodes().isNotEmpty() }
            tap("Remove media")
            ui.onNodeWithText(output, substring = true).assertDoesNotExist()
            tap("Delete from Models")
            waitForText(graph)
        }
        run("Add RGB preprocessing", "Attach sample photo", "[1, 224, 224, 3]", "input · [1, 3, 224, 224] · 602112 bytes")
        run("Add speech features", "Attach sample WAV", "[1, 32640]", "audio_signal · [1, 80,")
    }

    private fun openEmptyCatalog(download: String) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText(download).fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
    }

    private fun tap(text: String) {
        val action = hasText(text) and isEnabled() and hasClickAction()
        ui.waitUntil(90000) { ui.onAllNodes(action).fetchSemanticsNodes().size == 1 }
        ui.onNode(action).performScrollTo().performClick()
    }

    @Test fun spokenTicket() {
        openEmptyCatalog("Download MobileBERT")
        tap("Download MobileBERT")
        waitForText("Analyze ticket", 90000)
        tap("Add model")
        tap("Download NeMo")
        waitForText("Transcribe sample", 90000)
        ui.onNodeWithText("Use transcript as ticket").assertDoesNotExist()
        tap("Transcribe sample")
        tap("Use transcript as ticket")
        waitForText("Analyze ticket")
        ui.onNode(hasSetTextAction() and hasText("where is my brother now")).assertExists()
        ui.onNodeWithText("Suggested team · ", substring = true).assertDoesNotExist()
        tap("Analyze ticket")
        ui.waitUntil(60000) {
            ui.onAllNodesWithText("Suggested team · ", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        tap("Delete from Models")
        waitForText("Transcribe sample")
        removeExample("Download NeMo")
    }

    @Test fun storyInputs() {
        openEmptyCatalog("Download TinyStories")
        fun generate(expected: String) {
            waitForText("Generate story")
            ui.onNode(hasSetTextAction() and hasText(expected)).assertExists()
            ui.onNodeWithText("Prefill run", substring = true).assertDoesNotExist()
            ui.onNodeWithText("Logical feedback", substring = true).assertDoesNotExist()
            tap("Generate story")
            ui.waitUntil(45000) {
                ui.onAllNodesWithText("Prefill run", substring = true).fetchSemanticsNodes().isNotEmpty()
            }
            val result = ui.onNode(hasText(expected, substring = true) and !hasSetTextAction())
                .fetchSemanticsNode().config[androidx.compose.ui.semantics.SemanticsProperties.Text].single().text
            check(result.startsWith(expected) && result.length > expected.length)
        }
        tap("Download TinyStories")
        waitForText("Generate story", 90000)
        tap("Add model")
        tap("Download MobileNetV2")
        tap("Try sample photo")
        waitForText("Use top label in story", 45000)
        val labels = ui.onNode(hasText("cat ·", substring = true) or hasText("tabby", substring = true))
            .fetchSemanticsNode().config[androidx.compose.ui.semantics.SemanticsProperties.Text].single().text
        tap("Use top label in story")
        generate("Once upon a time, there was a " + labels.substringBefore(" ·"))
        tap("Add model")
        tap("Download NeMo")
        tap("Transcribe sample")
        waitForText("where is my brother now", 45000)
        tap("Use transcript in story")
        generate("where is my brother now")
        for (count in 3 downTo 1) {
            waitForText("Library (" + count + ")")
            tap("Delete from Models")
        }
        waitForText("Download TinyStories")
    }

    @Test fun streamSpeech() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Download NeMo").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNodeWithText("Download NeMo").performScrollTo().performClick()
        waitForText("Stream sample", 90000)
        if (InstrumentationRegistry.getArguments().getString("microphoneDenied") == "true") {
            val context = InstrumentationRegistry.getInstrumentation().targetContext
            check(context.checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) ==
                android.content.pm.PackageManager.PERMISSION_DENIED)
            ui.onNodeWithText("Start microphone").performScrollTo().performClick()
            ui.waitUntil(10000) {
                ui.onAllNodesWithText("Microphone access denied.", substring = true)
                    .fetchSemanticsNodes(atLeastOneRootRequired = false).isNotEmpty()
            }
            ui.onNodeWithText("Choose WAV").assertIsEnabled()
        }
        fun play() {
            val button = hasText("Stream sample") and isEnabled()
            ui.waitUntil(10000) { ui.onAllNodes(button).fetchSemanticsNodes().isNotEmpty() }
            ui.onNode(button).performScrollTo().performClick()
            ui.waitUntil(20000) {
                ui.onAllNodesWithText("Draft · 1 s", substring = true).fetchSemanticsNodes().isNotEmpty()
            }
            ui.onNodeWithText("Draft · 1 s · ", substring = true).assertExists()
            ui.onNodeWithText("Delete from Models").assertIsNotEnabled()
        }
        play()
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.STARTED)
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
        waitForText("Stream sample")
        ui.onNodeWithText("Draft · ", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Final · ", substring = true).assertDoesNotExist()
        play()
        ui.onNodeWithText("Finish utterance").performScrollTo().performClick()
        ui.waitUntil(10000) { ui.onAllNodesWithText("Final · ", substring = true).fetchSemanticsNodes().isNotEmpty() }
        play()
        waitForText("Final · 2040 ms", 30000)
        ui.onNodeWithText("where is my brother now").assertExists()
        ui.onNodeWithText("Draft · ", substring = true).assertDoesNotExist()
        transcribeAndRemove()
    }

    @Test fun speech() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Download NeMo").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNodeWithText("Download NeMo").performScrollTo().performClick()
        transcribeAndRemove()
    }

    private fun transcribeAndRemove() {
        waitForText("Transcribe sample", 90000)
        ui.onNodeWithText("Transcribe sample").performScrollTo().performClick()
        waitForText("where is my brother now", 45000)
        ui.onNodeWithText("Audio 2040 ms", substring = true).assertExists()
        ui.onNodeWithText("ms · RTF", substring = true).assertExists()
        removeExample("Download NeMo")
    }

    // Explicit opt-in on a disposable emulator with a synthetic camera only.
    @Test fun videoCameraFrames() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("syntheticCamera") == "frames")
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("video-frames").toFile()
        try {
            runner.context.assets.open("videoFrames.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            val owner = ui.activity
            runBlocking(kotlinx.coroutines.Dispatchers.Main) {
                for (front in listOf(true, false, true)) {
                    owner.withCameraFrames(owner, front) { next ->
                        ai.nxrt.Model.withInspected(root.absolutePath) { model ->
                            val driver = model.prepareVideoCaption()
                            var previous = -1L
                            repeat(3) { index ->
                                val frame = next()
                                try {
                                    assertTrue(frame.captureUs > previous)
                                    previous = frame.captureUs
                                    val update = driver.push(frame.bitmap.input(), previous, index == 2)
                                    assertEquals(ai.nxrt.CaptionUpdate.Idle, update)
                                } finally { frame.bitmap.recycle() }
                            }
                        }
                    }
                }
            }
        } finally { root.deleteRecursively() }
    }

    @Test fun liveCamera() {
        val mode = InstrumentationRegistry.getArguments().getString("syntheticCamera")
        assumeTrue(mode == "granted" || mode == "denied")
        assumeTrue(android.os.Build.FINGERPRINT.contains("emulator") || android.os.Build.MODEL.contains("sdk"))
        ui.onNodeWithText("Models").performClick()
        waitForText("Download MobileNetV2")
        ui.onNodeWithText("Download MobileNetV2").performScrollTo().performClick()
        waitForText("Start live camera", 75000)
        fun start() {
            ui.onNodeWithText("Start live camera").performScrollTo().performClick()
            if (mode == "denied") {
                // The system permission activity can briefly own the foreground.
                ui.waitUntil(10000) {
                    ui.onAllNodesWithText("Camera permission denied.", substring = true)
                        .fetchSemanticsNodes(atLeastOneRootRequired = false).isNotEmpty()
                }
                ui.onNodeWithText("Choose photo").assertIsEnabled()
                return
            }
            ui.waitUntil(30000) {
                val label = ui.onAllNodesWithText("Live camera · Classified frames ", substring = true)
                    .fetchSemanticsNodes().singleOrNull()?.config?.get(SemanticsProperties.Text)?.singleOrNull()
                (label?.text?.substringAfterLast(' ')?.toIntOrNull() ?: 0) >= 2
            }
            ui.onNodeWithContentDescription("Center crop").assertExists()
        }
        start()
        if (mode == "granted") {
            ui.onNodeWithText("Delete from Models").assertIsNotEnabled()
            ui.onNodeWithText("Stop camera").performScrollTo().performClick()
            waitForText("Start live camera")
            ui.onNodeWithContentDescription("Center crop").assertDoesNotExist()
            start()
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.STARTED)
            ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            waitForText("Start live camera")
            ui.onNodeWithContentDescription("Center crop").assertDoesNotExist()
        }
        removeExample("Download MobileNetV2")
    }

    @Test fun vision() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Download MobileNetV2").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNodeWithText("Download MobileNetV2").performScrollTo().performClick()
        waitForText("Try sample photo", 75000)
        ui.onNodeWithText("Try sample photo").performScrollTo().performClick()
        ui.waitUntil(30000) { ui.onAllNodesWithContentDescription("Center crop").fetchSemanticsNodes().isNotEmpty() }
        val cats = ui.onAllNodes(hasText("tabby", substring = true) or hasText("cat ·", substring = true))
            .fetchSemanticsNodes()
        removeExample("Download MobileNetV2")
        check(cats.isNotEmpty())
    }

    @Test fun searchHub() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Check Hub file").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        fun choose(target: SemanticsMatcher) {
            val button = target and isEnabled() and hasClickAction()
            ui.waitUntil(20000) { ui.onAllNodes(button).fetchSemanticsNodes().size == 1 }
            ui.onNode(button).performScrollTo().performClick()
        }
        choose(hasText("Search"))
        choose(hasText("Search Hugging Face"))
        choose(hasTestTag("repo-onnxmodelzoo/mnist-12"))
        choose(hasTestTag("file-mnist-12.onnx") and hasText("Estimated storage fit", substring = true))
        waitForText("Install model")
        ui.onNodeWithText("Declared license · ", substring = true).assertExists()
        ui.onNodeWithText("View model card").assertExists()
        ui.onNodeWithText("Inspect model").assertDoesNotExist()
        waitForText("Fresh install peak · 52286 B", substring = true)
        val root = InstrumentationRegistry.getInstrumentation().targetContext.noBackupFilesDir
        val original = ai.nxrt.ModelStore.budget(root)
        assumeTrue(original.charged == 0L && original.limit == null)
        val scenario = ui.activityRule.scenario
        try {
            scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            ai.nxrt.ModelStore.setLimit(root, 1)
            scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
            waitForText("Needs 26142 B more quota", substring = true)
        } finally {
            scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
            ai.nxrt.ModelStore.setLimit(root, original.limit)
            scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
        }
        waitForText("Estimated storage fit", substring = true)
        ui.onNodeWithText("Needs 26142 B more quota", substring = true).assertDoesNotExist()
    }

    @Test fun previewDirectory() {
        val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        for ((file, graph) in listOf("external.nxrtpackage" to true, "chat.nxrtpackage" to false)) {
            val bytes = assets.open(file).use { it.readBytes() }
            val preview = ai.nxrt.PackagePreview.fromTail(bytes, bytes.size.toLong())
            check(preview.hasManifest == graph)
            check(preview.metadataDocuments == if (graph) 0L else 1L)
            check(preview.declaredBytes > 0uL)
            check(runCatching { ai.nxrt.PackagePreview.fromTail(bytes, bytes.size + 1L) }.isFailure)
        }
    }

    @Test fun tensorWorkflow() {
        ui.onNodeWithText("Models").performClick()
        val add = "Add text generation example"
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText(add).fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNodeWithText(add).performScrollTo().performClick()
        waitForText("Inspect model")
        ui.onNodeWithText("Generate up to 128 tokens").assertDoesNotExist()
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        waitForText("Text workflow declared · execution untested")
        tap("Text workflow declared · execution untested")
        waitForText("Planned · cpu_ep · cpu:0 · execution untested", substring = true)
        waitForText("Declared I/O ·", substring = true)
        tap("Text workflow declared · execution untested")
        tap("Tensor workflow · step · nxrt.tensor")
        tap("Run tensor workflow")
        waitForText("history [1, 2, 1]", substring = true)
        val result = ui.onNodeWithTag("workflowResult")
        result.assertTextContains("logits [1, 1, 6]", substring = true)
        result.assertTextContains("Actual tensors · inputs 12 B · outputs 32 B", substring = true)
        result.assert(!hasText("Process RSS", substring = true))
        val payload = ui.onNodeWithTag("workflowPayload")
        payload.assertTextContains("inputs 12 B · outputs unknown", substring = true)
        val history = ui.onNodeWithTag("workflowOutput.history")
        val logits = ui.onNodeWithTag("workflowOutput.logits")
        history.performScrollTo().assertIsOn().performClick()
        payload.assertTextContains("inputs 12 B · outputs 24 B", substring = true)
        result.assertDoesNotExist()
        logits.performScrollTo().performClick()
        ui.onNodeWithText("Run tensor workflow").assertIsNotEnabled()
        logits.performClick()
        tap("Run with memory checks")
        waitForText("logits [1, 1, 6]", substring = true)
        result.assertTextContains("Actual tensors · inputs 12 B · outputs 24 B", substring = true)
        result.assertTextContains("Process RSS · before ", substring = true)
        result.assertTextContains(" · closed ", substring = true)
        result.assertTextContains("Process lifetime peak RSS", substring = true)
        result.assertTextContains("logits [1, 1, 6]", substring = true)
        result.assert(!hasText("history [", substring = true))
        removeExample(add)
    }

    @Test fun scopedGenerationCancellation() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File.createTempFile("scoped", ".nxrtpackage", context.cacheDir)
        try {
            context.assets.open("chat.nxrtpackage").use { input -> file.outputStream().use { input.copyTo(it) } }
            val previous = ai.nxrt.Model.withInspected(file.absolutePath) { it.generationChoices.single() }
            ai.nxrt.Model.withInspected(file.absolutePath, disabledDrivers = setOf("pkg.nxrt.text.generate@1")) { restricted ->
                try {
                    restricted.prepareGeneration(previous)
                    fail("Reused a generation view excluded by current policy")
                } catch (error: IllegalArgumentException) {
                    assertTrue(error.message.orEmpty().contains("Inspect the model again"))
                }
            }
            lateinit var cancelled: ai.nxrt.Model
            var received = false
            val job = launch {
                ai.nxrt.Model.withInspected(file.absolutePath) { model ->
                    cancelled = model
                    val choice = model.generationChoices.single()
                    val program = model.prepareGeneration(choice)
                    program.generate(ai.nxrt.GenerationModel.Input.Text("user hello assistant"), 2, rendering = ai.nxrt.TokenRendering.IDS).collect {
                        received = true
                        cancel()
                        kotlinx.coroutines.yield()
                    }
                }
            }
            job.join()
            assertTrue(received && job.isCancelled)
            cancelled.awaitClosed()
            ai.nxrt.Model.withInspected(file.absolutePath) { model ->
                val choice = model.generationChoices.single()
                val program = model.prepareGeneration(choice)
                val ids = mutableListOf<Long>()
                program.generate(ai.nxrt.GenerationModel.Input.Text("user hello assistant"), 2, rendering = ai.nxrt.TokenRendering.IDS).collect { ids += it.token }
                assertEquals(listOf(4L, 5L), ids)
            }
        } finally {
            file.delete()
        }
    }

    @Test fun transferTextBetweenPackages() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("transferText") == "true")
        fun generateReply() {
            tap("Write a story")
            tap("Use installed package")
            waitForText("00 Multiple views", substring = true)
            ui.onNodeWithText("00 Multiple views", substring = true).performClick()
            runCompletion()
        }
        generateReply()
        val keep = "Keep text for another tool"
        tap(keep)
        ui.onNodeWithText("Discard text").performClick()
        ui.onNodeWithText("Use kept text as message").assertDoesNotExist()
        tap(keep)
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.CREATED)
        ui.activityRule.scenario.moveToState(androidx.lifecycle.Lifecycle.State.RESUMED)
        ui.onNodeWithText("Discard text").assertDoesNotExist()
        ui.onNodeWithText("Use kept text as message").assertDoesNotExist()

        ui.onNodeWithText("‹ Back").performClick()
        generateReply()
        tap(keep)
        ui.onNodeWithText("‹ Back").performClick()
        exploreLargePackage("Text to speech", "00 Voice fixture", 256)
        tap("Speech synthesis · narrate")
        ui.onNodeWithText("Synthesize speech").assertIsNotEnabled()
        tap("Use kept text as speech input")
        ui.onNodeWithTag("synthesisInput").assertTextContains("reply")
        ui.onNodeWithText("Discard text").assertDoesNotExist()
        ui.onNodeWithText("Play speech").assertDoesNotExist()
        tap("Synthesize speech")
        waitForText("16 kHz mono", 45000, substring = true)
        ui.onNodeWithText("Play speech").assertExists()
    }

    @Test fun multipleGenerationViews() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("multiText") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Multiple views", substring = true)
        tap("Inspect model")
        runCompletion()
    }

    @Test fun explorePackage() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("multiText") == "true")
        fun choosePackage() {
            tap("Use installed package")
            waitForText("00 Multiple views", substring = true)
            ui.onNodeWithText("00 Multiple views", substring = true).performClick()
        }
        tap("Generate art")
        choosePackage()
        waitForText("No matching workflow for this scenario. Choose another package or use the example.")
        ui.onNodeWithTag("generation-input").assertDoesNotExist()
        tap("Use example")
        waitForText("Download Kolam Kala")
        ui.onNodeWithText("‹ Back").performClick()
        tap("Write a story")
        if (InstrumentationRegistry.getArguments().getString("missingExample") == "true") {
            waitForText("Example unavailable in this build.", substring = true)
            ui.onNodeWithText("Download TinyStories").assertDoesNotExist()
        } else {
            waitForText("Download TinyStories")
        }
        choosePackage()
        runCompletion()
    }

    private fun runCompletion() {
        waitForText("Text generation · complete")
        ui.onNodeWithText("Text generation · reply").assertExists()
        ui.onNodeWithText("Use chat template").assertIsOn()
        ui.onNodeWithText("Generate up to 6 tokens").assertIsNotEnabled()
        tap("Output limit · 6 tokens")
        ui.onNodeWithText("2").performClick()
        ui.onAllNodesWithTag("generation-input")[0].performScrollTo().performTextReplacement("user hello assistant")
        tap("Generate up to 2 tokens")
        waitForText("Finished · EOS")
        ui.onNodeWithTag("generation-output").assertTextEquals("reply")
    }

    @Test fun photoChatUi() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("photoChatUI") == "true")
        ui.onNodeWithText("Models").performClick()
        waitForText("00 Photo chat fixture", substring = true)
        tap("Inspect model")
        tap("Use sample photo")
        waitForText("Clear conversation")
        for ((turn, question) in listOf("color", "again").withIndex()) {
            ui.onNodeWithTag("generation-input").performScrollTo().performTextReplacement(question)
            tap("Generate up to 128 tokens")
            val tag = if (turn == 0) "turn-1" else "turn-3"
            ui.waitUntil(15000) { ui.onAllNodesWithTag(tag).fetchSemanticsNodes().isNotEmpty() }
            ui.onNodeWithTag(tag).assertTextEquals("red")
        }
        tap("Clear conversation")
        ui.onNodeWithTag("turn-1").assertDoesNotExist()
        ui.onNodeWithText("Attach photo").assertExists()
        ui.onNodeWithText("Clear conversation").assertDoesNotExist()
    }

    @Test fun packagedGeneration() {
        val phase = InstrumentationRegistry.getArguments().getString("generationPhase")
        require(phase == null || phase == "install" || phase == "reopen")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val marker = File(context.cacheDir, "generation-test-owner")
        fun installation() = ai.nxrt.ModelStore.roots(context.noBackupFilesDir).single().name
        val pid = android.os.Process.myPid()
        if (phase == "reopen") {
            val saved = marker.readLines()
            check(saved.size == 2 && saved[0].toInt() != pid && saved[1] == installation()) {
                "Reopen the same installation in a new process."
            }
        }
        ui.onNodeWithText("Models").performClick()
        val add = "Add text generation example"
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText(add).fetchSemanticsNodes().isNotEmpty()
        }
        if (phase != "reopen") {
            assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
            ui.onNodeWithText(add).performScrollTo().performClick()
        }
        waitForText("Inspect model")
        ui.onNodeWithText("Generate up to 128 tokens").assertDoesNotExist()
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        waitForText("Text workflow declared · execution untested")
        val chat = ui.onNodeWithText("Use chat template")
        chat.assertIsOn()
        fun generate(tag: String, expected: String, tokens: Int) {
            val ready = hasText("Generate up to 128 tokens") and isEnabled()
            ui.waitUntil(10000) { ui.onAllNodes(ready).fetchSemanticsNodes().size == 1 }
            val button = ui.onNode(ready)
            ui.waitUntil(10000) { button.performScrollTo().isDisplayed() }
            button.assertIsDisplayed().performSemanticsAction(SemanticsActions.OnClick)
            ui.waitUntil(30000) {
                ui.onAllNodes(hasTestTag("generation-status") and !hasText("Loading decoder…") and
                    !hasText("Generating…")).fetchSemanticsNodes().isNotEmpty()
            }
            ui.onNodeWithTag("generation-status").assertTextEquals("Finished · EOS")
            ui.onNodeWithTag(tag).assertTextEquals(expected)
            ui.waitUntil(10000) {
                ui.onAllNodesWithText("$tokens token events", substring = true).fetchSemanticsNodes().isNotEmpty()
            }
            ui.onNodeWithText("Prefill run", substring = true).assertExists()
            ui.onNodeWithText("Logical feedback", substring = true).assertExists()
            ui.waitUntil(10000) { ui.onAllNodes(hasTestTag("generation-input") and isEnabled()).fetchSemanticsNodes().size == 1 }
        }
        val input = ui.onNodeWithTag("generation-input")
        fun setPrompt(text: String) {
            // Keep the IME from changing the viewport while scrolling between turns.
            input.performScrollTo().performSemanticsAction(SemanticsActions.SetText) {
                it(androidx.compose.ui.text.AnnotatedString(text))
            }
            input.assertTextContains(text)
        }
        ui.onNodeWithText("Text generation · reply").assertExists()
        if (phase == "reopen") {
            ui.onNodeWithText("Generate up to 128 tokens").assertIsNotEnabled()
            ui.onNodeWithText("Clear conversation").assertDoesNotExist()
            ui.onNodeWithTag("turn-1").assertDoesNotExist()
            ui.onNodeWithTag("generation-status").assertDoesNotExist()
            ui.onNodeWithText("Logical feedback", substring = true).assertDoesNotExist()
        }
        setPrompt("hello")
        generate("turn-1", "reply", 2)
        if (phase == "install") {
            setPrompt("unsent")
            marker.writeText("$pid\n${installation()}")
            return
        }
        setPrompt("hello hello")
        generate("turn-3", "reply", 2)
        ui.onNodeWithText("Clear conversation").performScrollTo().performClick()
        ui.onNodeWithTag("turn-1").assertDoesNotExist()
        setPrompt("hello hello")
        generate("turn-1", "reply reply", 3)
        chat.performScrollTo().performClick()
        chat.assertIsOff()
        ui.onNodeWithTag("turn-1").assertDoesNotExist()
        setPrompt("user hello assistant")
        generate("generation-output", "reply", 2)
        ui.onNodeWithText("Logical feedback · 4 rows · 16 B", substring = true).assertExists()
        removeExample(add)
        if (phase == "reopen") check(marker.delete())
    }

    @Test fun resumePackageAfterRecreation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val directory = context.noBackupFilesDir
        val downloads = HubInstaller(directory)
        assumeTrue(downloads.list().isEmpty() && directory.listFiles()?.none { it.name.startsWith("ModelLab") } == true)
        val payload = context.assets.open("external.nxrtpackage").use { it.readBytes() }
        val digest = java.security.MessageDigest.getInstance("SHA-256").digest(payload).joinToString("") { "%02x".format(it) }
        val pin = HubArtifact(
            """{"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"external.nxrtpackage",
               "sha256":"$digest","bytes":${payload.size}}""",
            limit,
        )
        runBlocking {
            launch {
                cancel()
                downloads.install(pin, emptyList()) { _, _ -> }
            }.join()
        }
        val cache = File(downloads.list().single().root, ".transfers")
        check(cache.mkdir())
        val part = File(cache, pin.file(cache).name + ".${pin.bytes}.part")
        part.writeBytes(payload)
        ui.activityRule.scenario.recreate()
        ui.onNodeWithText("Models").performClick()
        waitForText("Resume download")
        ui.onNodeWithText("Resume download").performScrollTo().performClick()
        waitForText("Inspect model")
        ui.onNodeWithText("Unfinished downloads").assertDoesNotExist()
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        waitForText("Package default graph · weights checked at load")
        ui.onNodeWithText("Run locally").performScrollTo().performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Y · [1] · 4 bytes\n2.0", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        removeExample("Add bundled .nxrtpackage")
    }

    @Test fun packagedGraph() {
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Add bundled .nxrtpackage").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNodeWithText("Add bundled .nxrtpackage").performScrollTo().performClick()
        waitForText("Inspect model")
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        waitForText("Package default graph · weights checked at load")
        waitForText("Text workflow unavailable")
        ui.onNodeWithText("Generate up to ", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Use chat template").assertDoesNotExist()
        ui.onNodeWithText("Model limit · 64 MiB").performScrollTo().performClick()
        ui.onNodeWithText("256 MiB").performClick()
        waitForText("Model limit · 256 MiB")
        ui.onNodeWithText("Text workflow unavailable").assertDoesNotExist()
        ui.onNodeWithText("Inspect model").performScrollTo().performClick()
        waitForText("Package default graph · weights checked at load")
        ui.onNodeWithText("inputs 4 B · outputs 4 B", substring = true).assertExists()
        if (BuildConfig.BUNDLED_DRIFT_GLES) {
            ui.onNodeWithText("Placement · Automatic").performScrollTo().performClick()
            ui.onNodeWithText("Require Drift GLES").performClick()
        }
        ui.onNodeWithText("Check placement").performScrollTo().performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Placement prepared", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("Execution and peak memory unverified", substring = true).assertExists()
        ui.onNodeWithText("Native load · ", substring = true).assertExists()
        ui.onNodeWithText("Process RSS · before", substring = true).assertExists()
        ui.onNodeWithText("Y · [1]", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Run locally").performScrollTo().performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Y · [1] · 4 bytes\n2.0", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        val owner = if (BuildConfig.BUNDLED_DRIFT_GLES) "Provider · ml_drift" else "Provider · "
        ui.onNodeWithText(owner, substring = true).assertExists()
        ui.onNodeWithText("Estimate activations · 1 run").performScrollTo().performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Activation estimate · ", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        if (BuildConfig.BUNDLED_DRIFT_GLES) {
            ui.onNodeWithText("unavailable for partitioned execution", substring = true).assertExists()
        } else {
            ui.onNodeWithText("Activation estimate · unavailable", substring = true).assertDoesNotExist()
        }
        ui.onNodeWithText(owner, substring = true).assertExists()
        ui.onNodeWithText("Largest post-run RSS", substring = true).assertExists()
        ui.onNodeWithText("Y · [1] · 4 bytes\n2.0", substring = true).assertExists()
        ui.onNodeWithText("Local measurements").assertDoesNotExist()
        ui.onNodeWithText("Compare 5 runs with CPU").performScrollTo().performClick()
        ui.waitUntil(15000) {
            ui.onAllNodesWithText("Final outputs agree · 4 B", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        val replay = ui.onNodeWithText("Replay · external-zero-v1", substring = true)
        if (BuildConfig.BUNDLED_DRIFT_GLES) replay.assertDoesNotExist() else replay.assertExists()
        if (!BuildConfig.BUNDLED_DRIFT_GLES && Build.VERSION.SDK_INT >= 29 &&
            Build.HARDWARE.startsWith("ranchu")) {
            ui.onNodeWithText("Compare 5 runs with CPU").performScrollTo().performClick()
            ui.waitUntil(15000) {
                ui.onAllNodesWithText("Previous comparison · final outputs agreed", substring = true)
                    .fetchSemanticsNodes().isNotEmpty()
            }
        }
        ui.onNodeWithText("CPU before · ", substring = true).assertExists()
        ui.onNodeWithText("CPU after · ", substring = true).assertExists()
        ui.onNodeWithText("CPU warm median", substring = true).assertExists()
        ui.onNodeWithText("Activation estimate · ", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Use Estimate activations for a separate run.", substring = true).assertExists()
        val page = android.system.Os.sysconf(android.system.OsConstants._SC_PAGESIZE)
        ui.onNodeWithText("Environment ", substring = true).assertExists()
        ui.onNodeWithText("$page B pages", substring = true).assertExists()
        ui.onNodeWithText(owner, substring = true).assertExists()
        ui.onNodeWithText("Delete from Models").performScrollTo().performClick()
        waitForText("Add bundled .nxrtpackage")
    }

    @Test fun externalWeights() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        fun tap(title: String) {
            val button = hasText(title) and isEnabled() and hasClickAction()
            ui.waitUntil(30000) { ui.onAllNodes(button).fetchSemanticsNodes().size == 1 }
            ui.onNode(button).performScrollTo().performClick()
        }
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Check Hub file").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        ui.onNode(hasSetTextAction()).performTextReplacement("https://huggingface.co/wenyun/cnn-mnist-digit-recognition/blob/70e94ef5c4153fc0490cb0d424c35c435b46a65c/model.onnx")
        tap("Check Hub file")
        tap("Install model")
        tap("Inspect model")
        waitForText("External weights required · 9 tensors")
        ui.onNodeWithText("Run locally").assertIsNotEnabled()
        tap("Check Hub weights")
        waitForText("model.onnx.data · 696960 bytes", 30000)
        tap("Install weights")
        waitForText("External weights installed", 45000)
        // Simulate process death after publication, before committing the record.
        val root = ui.activity.noBackupFilesDir.listFiles()!!.single { it.name.startsWith("ModelLab-") }
        check(root.resolve("group.json").renameTo(root.resolve("pending.json")))
        ui.activityRule.scenario.recreate()
        ui.onNodeWithText("Models").performClick()
        tap("Inspect model")
        waitForText("External weights verified")
        check(root.resolve("group.json").isFile && !root.resolve("pending.json").exists())
        tap("Run locally")
        ui.waitUntil(30000) {
            ui.onAllNodesWithText("logits · [1, 10] · 40 bytes", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        tap("Delete from Models")
        waitForText("Check Hub file")
    }

    @Test fun publicModel() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("liveHub") == "true")
        fun click(text: String) {
            waitForText(text, 45000)
            ui.onNodeWithText(text).performScrollTo().performClick()
        }
        ui.onNodeWithText("Models").performClick()
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isNotEmpty() ||
                ui.onAllNodesWithText("Check Hub file").fetchSemanticsNodes().isNotEmpty()
        }
        assumeTrue(ui.onAllNodesWithText("Inspect model").fetchSemanticsNodes().isEmpty())
        click("Check Hub file")
        waitForText("Install model")
        ui.onNodeWithText("Declared license · ", substring = true).assertExists()
        click("Install model")
        waitForText("Inspect model", 45000)
        click("Add model")
        click("Add bundled ReLU")
        waitForText("Library (2)")
        click("Inspect model")
        waitForText("Source IR 11 · opset 29")
        click("Run locally")
        ui.waitUntil(10000) {
            ui.onAllNodesWithText("Y · [1, 4] · 16 bytes", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.activityRule.scenario.recreate()
        ui.onNodeWithText("Models").performClick()
        click("Library (2)")
        ui.onAllNodesWithText("mnist-12.onnx ·", substring = true).onLast().performClick()
        click("Inspect model")
        waitForText("Source IR 7 · opset 12")
        click("Compare 5 runs with CPU")
        waitForText("Replay · mnist-zero-v1", substring = true)
        click("Placement · Automatic")
        waitForText("Prefer QNN")
        ui.onNodeWithText("Prefer QNN").performClick()
        click("Run locally")
        ui.waitUntil(15000) {
            ui.onAllNodesWithText("Plus214_Output_0 · [1, 10] · 40 bytes", substring = true)
                .fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("CPU fallback ·", substring = true).assertExists()
        click("Measure 5 runs")
        ui.waitUntil(15000) {
            ui.onAllNodesWithText("cpu · fallback · 5 runs", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("call limit", substring = true).assertExists()
        ui.onNodeWithText("Process lifetime peak RSS", substring = true).assertExists()
        ui.onNodeWithText("Largest post-run RSS", substring = true).assertExists()
        ui.onNodeWithText("Largest post-run RSS · unavailable", substring = true).assertDoesNotExist()
        ui.onNodeWithText("Warm 4 (ms)", substring = true).assertExists()
        click("Compare 5 runs with CPU")
        ui.waitUntil(15000) {
            ui.onAllNodesWithText("Final outputs agree · 40 B", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("cpu · fallback · 5 runs", substring = true).assertExists()
        click("Measure 51 runs")
        ui.waitUntil(20_000) {
            ui.onAllNodesWithText("Warm 50 (ms)", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        ui.onNodeWithText("p95", substring = true).assertExists()
        click("Library (2)")
        ui.onNodeWithText("relu.onnx.textproto ·", substring = true).performClick()
        ui.onNodeWithText("Share diagnostics").assertDoesNotExist()
        ui.onNodeWithText("Run locally").assertDoesNotExist()
        click("Delete from Models")
        waitForText("Library (1)")
        click("Inspect model")
        waitForText("Source IR 7 · opset 12")
        click("Run locally")
        ui.waitUntil(15000) {
            ui.onAllNodesWithText("Plus214_Output_0 · [1, 10] · 40 bytes", substring = true)
                .fetchSemanticsNodes().isNotEmpty()
        }
        click("Delete from Models")
        waitForText("Check Hub file")
    }
}
