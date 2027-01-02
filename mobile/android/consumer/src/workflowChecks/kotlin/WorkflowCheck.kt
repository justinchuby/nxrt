package ai.nxrt.consumer

import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.ExecutionDevice
import ai.nxrt.PlacementPolicy
import ai.nxrt.Model
import ai.nxrt.PackagePreview
import ai.nxrt.PreviewDecision
import ai.nxrt.Publication.Kind
import ai.nxrt.Publication.Operation
import ai.nxrt.StreamMetrics
import ai.nxrt.Tensor
import ai.nxrt.TensorChunk
import ai.nxrt.TokenRendering
import ai.nxrt.NxrtException
import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

private fun checkProjection(context: Context) {
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "projection").toFile()
    try {
        for ((asset, name) in listOf("projection.yaml" to "inference_metadata.yaml",
            "relu.onnx.textproto" to "model.onnx.textproto")) {
            context.assets.open(asset).use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        val input = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 2f, 0f, 3f))
        for ((contract, arg, result) in listOf(Triple("nxrt.tensor", "features", "scores"),
            Triple("nxrt.projection", "sample", "confidence"))) {
            Model.inspect(root.path).use { model ->
                val descriptor = model.descriptors.single { it.contract == contract }
                check(descriptor.entry == "evaluate" && descriptor.execution.workflowIOBytes == 32L)
                val ports = checkNotNull(descriptor.tensors)
                val key = ports.inputs.keys.single()
                val output = ports.outputs.keys.single()
                check(key == arg && ports.inputs.getValue(key).required == true)
                check(ports.inputs.getValue(key).shape == listOf(Model.Dimension.Fixed(1), Model.Dimension.Fixed(4)))
                check(output == result && ports.outputs.getValue(output).dtype == "float32")
                val prepared = model.prepareTensors(if (contract == "nxrt.tensor") null else descriptor.entry,
                    contract, descriptor.version)
                try {
                    prepared.run(mapOf("X" to input), listOf(output))
                    error("Private graph input accepted")
                } catch (_: NxrtException) {}
                if (contract == "nxrt.tensor") {
                    val direct = prepared.run(mapOf(key to input), listOf(output)).getValue(output)
                    val view = model.descriptors.single { it.contract == "nxrt.projection" }
                    val projection = checkNotNull(view.entry)
                    val projectedPorts = checkNotNull(view.tensors)
                    val alias = projectedPorts.inputs.keys.single()
                    val requested = projectedPorts.outputs.keys.single()
                    try {
                        prepared.run(mapOf(key to input), listOf(requested), projection)
                        error("Projection accepted the original port")
                    } catch (_: NxrtException) {}
                    val projected = prepared.run(mapOf(alias to input), listOf(requested), projection)
                    check(projected.getValue(requested).toFloatArray().contentEquals(direct.toFloatArray()))
                }
                val values = prepared.run(mapOf(key to input), listOf(output)).getValue(output)
                check(values.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f)))
            }
        }
    } finally {
        root.deleteRecursively()
    }
}

private fun checkPcmCtc(context: Context) {
    if (context.assets.list("pcm-ctc").isNullOrEmpty()) return
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "ctc").toFile()
    try {
        for (name in listOf("inference_metadata.json", "model.onnx", "features.onnx.textproto", "tokens.txt")) {
            context.assets.open("pcm-ctc/$name").use { input ->
                root.resolve(name).outputStream().use { input.copyTo(it) }
            }
        }
        val bytes = context.assets.open("pcm-ctc/audio.f32").use { it.readBytes() }
        val clip = Tensor(1, longArrayOf(1, bytes.size.toLong() / 4), bytes)
        Model.inspect(root.path, maxLoadBytes = 30_000_000).use { model ->
            check(model.descriptors.any { it.entry == "ctc" && it.contract == "pkg.nxrt.speech.ctc" })
            check(model.prepareCTC().transcribe(clip, 16_000) == "where is my brother now")
        }
    } finally {
        root.deleteRecursively()
    }
}

private fun checkTinyStories(context: Context) {
    if (context.assets.list("tiny-stories").isNullOrEmpty()) return
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "stories").toFile()
    try {
        for (name in listOf("inference_metadata.json", "model.onnx", "text.json")) {
            context.assets.open("tiny-stories/$name").use { input ->
                root.resolve(name).outputStream().use { input.copyTo(it) }
            }
        }
        Model.inspect(root.path, maxLoadBytes = 16_000_000).use { model ->
            val prepared = model.prepareTensors()
            val events = runBlocking {
                withTimeout(60_000) {
                    prepared.tokens("Once upon a time", "generate", 64, 32,
                        rendering = TokenRendering.WITH_PROMPT).toList()
                }
            }
            check(events.size == 32)
            events.forEachIndexed { i, event ->
                check(event.consumed == 4L + i && event.feedbackBytes == event.consumed * 4096)
            }
            check(checkNotNull(events.last().text).startsWith("Once upon a time, there was a little girl"))
        }
    } finally {
        root.deleteRecursively()
    }
}

private fun checkGeneration(context: Context) {
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "generation").toFile()
    try {
        val bytes = context.assets.open("generation.nxrtpackage").use { it.readBytes() }
        val preview = PackagePreview.fromTail(bytes, bytes.size.toLong())
        check(!preview.hasManifest && preview.metadataDocuments == 1L && preview.declaredBytes > 0uL)
        try {
            PackagePreview.fromTail(bytes, bytes.size + 1L)
            error("Accepted an inconsistent directory offset")
        } catch (_: NxrtException) {}
        val archive = root.resolve("generation.nxrtpackage")
        archive.writeBytes(bytes)
        runBlocking { Model.checkTextGeneration(archive) }
        check(archive.delete())
        for (name in listOf("inference_metadata.yaml", "dialog.jinja", "head.onnx.textproto", "text.json")) {
            context.assets.open("generation/$name").use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        runBlocking { Model.checkTextGeneration(root) }
        ConcurrencyLimiter(1).use { limiter ->
            Model.inspect(root.path, admission = limiter).use { model ->
                val (key, view) = model.descriptors.single { it.contract == "nxrt.tensor" }.generation.entries.single()
                check(view.chat == true && key == "reply" && view.status == "needs_preparation" && view.maxRows == 16L)
                check(view.inputRows == 3L && view.vocabSize == 3L && view.stopIds == emptyList<Long>())
                val prepared = model.prepareTensors()
                val ids = Tensor.longs(longArrayOf(1, 1), longArrayOf(0))
                fun logits() = prepared.run(mapOf("ids" to ids), listOf("logits")).getValue("logits").toFloatArray()
                val before = logits()
                check(before.contentEquals(floatArrayOf(0f, 1f, 0f)))
                runBlocking {
                    withTimeout(15_000) {
                        fun events(policy: String? = null, prompt: String = "a", limit: Int = 4) =
                            prepared.tokens(prompt, key, 1, limit, queueItems = 1, samplingJson = policy)
                        check(events(limit = 0).toList().isEmpty())
                        try {
                            events(limit = -1).toList()
                            error("Negative generation limit accepted")
                        } catch (_: IllegalArgumentException) {}
                        check(events().take(1).toList().single().token == 1L)
                        try {
                            events(prompt = "a k").toList()
                            error("Oversized prompt accepted")
                        } catch (_: NxrtException) {}
                        val policy = """{"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}"""
                        val draw = events(policy).toList()
                        check(draw.mapIndexed { i, event ->
                            check(!event.stopped && event.consumed == i + 1L)
                            event.token
                        } == listOf(0L, 1L, 0L, 1L))
                        check(draw.all { it.text == null })
                        val rendered = prepared.tokens("a", key, 1, 4, queueItems = 1,
                            samplingJson = policy, rendering = TokenRendering.GENERATED).toList()
                        check(rendered.map { it.copy(text = null, elapsedNs = 0, changed = false) } ==
                            draw.map { it.copy(elapsedNs = 0) })
                        val story = prepared.tokens("a", key, 1, 4, queueItems = 1,
                            samplingJson = policy, rendering = TokenRendering.WITH_PROMPT).toList()
                        check(story.all { it.changed && it.elapsedNs >= 0 && it.feedbackBytes == 0L })
                        check(story.map { it.text } == rendered.map { "a " + it.text })
                        check(rendered.map { it.text } == listOf("a", "a k", "a k a", "a k a k"))
                        val history = listOf(ChatMessage(ChatMessage.Role.USER, "a"),
                            ChatMessage(ChatMessage.Role.ASSISTANT, "k"), ChatMessage(ChatMessage.Role.USER, "a"))
                        fun chat(options: ChatOptions, ceiling: Int) =
                            prepared.chat(history, key, options, ceiling, 4, queueItems = 1, samplingJson = policy)
                        val options = ChatOptions(128, 4096)
                        for ((limits, ceiling) in listOf(ChatOptions(1, 4096) to 4,
                            ChatOptions(128, 1) to 4, options to 3)) {
                            try {
                                chat(limits, ceiling).toList()
                                error("Chat limit ignored")
                            } catch (_: NxrtException) {}
                        }
                        val tools = options.copy(toolsJson = """[{"name":"a"}]""")
                        for ((limits, ceiling) in listOf(options to 4, tools to 5)) {
                            val reply = chat(limits, ceiling).toList()
                            check(reply.map { it.copy(elapsedNs = 0) } ==
                                rendered.map { it.copy(consumed = it.consumed + ceiling - 1, elapsedNs = 0) })
                        }
                        try {
                            events("""{"select":"greedy","stages":[{"top_k":2}]}""").toList()
                            error("Invalid sampling policy accepted")
                        } catch (_: NxrtException) {}
                        check(events(policy).toList().map { it.copy(elapsedNs = 0) } == draw.map { it.copy(elapsedNs = 0) })
                        check(events().toList().map { it.token } == listOf(1L, 1L, 1L, 1L))
                    }
                }
                check(logits().contentEquals(before))
            }
        }
        val driver = "pkg.nxrt.text.generate@1"
        try {
            Model.inspect(root.path, disabledDrivers = setOf("missing-revision")).close()
            error("Invalid driver accepted")
        } catch (error: NxrtException) {
            check(error.message.orEmpty().contains("missing-revision"))
        }
        Model.inspect(root.path, disabledDrivers = setOf(driver, "example.other@2")).use { model ->
            val disabled = model.descriptors.single { it.contract == "nxrt.tensor" }.generation.getValue("reply")
            check(disabled.status == "unavailable" && disabled.reason.orEmpty().contains(driver))
            val report = model.workflowReport
            check(report.inputInterfaces.any { it.tensors != null })
            check(driver in report.summary && "reply · " in report.summary)
            val direct = model.prepareTensors()
            val input = Tensor.longs(longArrayOf(1, 1), longArrayOf(0))
            val raw = direct.run(mapOf("ids" to input), listOf("logits")).getValue("logits").toFloatArray()
            try {
                runBlocking { direct.tokens("a", "reply", 1, 4).toList() }
                error("Disabled generation started")
            } catch (error: NxrtException) {
                check(error.message.orEmpty().contains(driver) && error.message.orEmpty().contains("reply"))
            }
            val scores = direct.run(mapOf("tokens" to input), listOf("scores"), "raw").getValue("scores")
            check(raw.contentEquals(floatArrayOf(0f, 1f, 0f)) && scores.toFloatArray().contentEquals(raw))
        }
        val declaration = root.resolve("inference_metadata.yaml")
        declaration.writeText(declaration.readText().replace("    contract:", "    requirement: required\n    contract:"))
        Model.inspect(root.path, disabledDrivers = setOf(driver)).use { model ->
            check(model.descriptors.size == 2 && model.descriptors.all {
                it.status == "unavailable" && it.reason.orEmpty().contains(driver)
            })
            try {
                model.prepareTensors()
                error("Prepared without a required driver")
            } catch (_: NxrtException) {}
        }
        check(root.resolve("dialog.jinja").delete())
        try {
            runBlocking { Model.checkTextGeneration(root) }
            error("Accepted a missing chat template")
        } catch (failure: NxrtException) {
            check(failure.message.orEmpty().contains("dialog.jinja"))
        }
    } finally {
        root.deleteRecursively()
    }
}

internal fun checkInspectedTensors(context: Context) {
    checkGeneration(context)
    checkPcmCtc(context)
    checkTinyStories(context)
    checkProjection(context)
    val root = java.nio.file.Files.createTempDirectory(context.cacheDir.toPath(), "normalize").toFile()
    try {
        for ((asset, name) in listOf("inference_metadata.json" to "inference_metadata.json",
            "mobilenet_input.onnx.textproto" to "model.onnx.textproto")) {
            context.assets.open(asset).use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        Model.inspect(root.path, placement = PlacementPolicy.Require(ExecutionDevice.WEBGPU)).use {
            val report = it.workflowReport
            check(report.inputInterfaces.isEmpty())
            check("Unavailable · execution.device" in report.summary && "Planned ·" !in report.summary)
        }
        Model.inspect(root.path, placement = PlacementPolicy.Prefer(ExecutionDevice.WEBGPU)).use { model ->
            val report = model.workflowReport
            check("Planned · cpu_ep · cpu:0 · execution untested" in report.summary)
            check("Declared I/O · 752640 B" in report.summary && "Fallback · " in report.summary)
            val execution = report.inputInterfaces.single().execution
            check(execution.device == "cpu:0" && execution.fallback != null)
            check(execution.workflowIOBytes == 224L * 224 * 3 * 5)
            check(model.speech == null && model.descriptors.single().contract == "nxrt.tensor")
            val prepared = model.prepareTensors()
            val plane = 224 * 224
            val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
            val std = floatArrayOf(0.229f, 0.224f, 0.225f)
            for (pixel in listOf(0, 255)) {
                val rgb = Tensor(2, longArrayOf(1, 224, 224, 3), ByteArray(plane * 3) { pixel.toByte() })
                val result = prepared.run(mapOf("rgb" to rgb), listOf("input")).getValue("input")
                check(result.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
                val values = result.toFloatArray()
                for (channel in 0..2) {
                    val expected = (pixel / 255f - mean[channel]) / std[channel]
                    check((0 until plane).all { kotlin.math.abs(values[channel * plane + it] - expected) < 1e-5f })
                }
            }
        }
        for ((asset, name) in listOf("classifier.json" to "inference_metadata.json",
            "relu.onnx.textproto" to "model.onnx.textproto")) {
            context.assets.open(asset).use { input -> root.resolve(name).outputStream().use { input.copyTo(it) } }
        }
        val pixels = Tensor.floats(longArrayOf(1, 4), floatArrayOf(-1f, 2f, 0f, 3f))
        Model.inspect(root.path).use { model ->
            val stream = model.prepareTensorStream()
            runBlocking {
                withTimeout(15_000) {
                    // An input source can stop independently while the collector
                    // is blocked in JNI. Preserve its cause and release this run.
                    for (mode in listOf("throw", "cancel", "fail")) {
                        val stopped = mutableListOf<StreamMetrics>()
                        val source = flow<Tensor> {
                            when (mode) {
                                "throw" -> throw CancellationException("source stopped")
                                "cancel" -> currentCoroutineContext().cancel(CancellationException("source stopped"))
                                else -> throw IllegalArgumentException("source failed")
                            }
                        }
                        val failure = runCatching {
                            stream.map(source, "pixels", "scores", 16, 16, queueItems = 1) {
                                stopped.add(it)
                            }.toList()
                        }.exceptionOrNull()
                        currentCoroutineContext().ensureActive()
                        if (mode == "fail") {
                            check(failure is IllegalArgumentException && failure.message == "source failed") { "Source error lost: $failure" }
                        } else {
                            check(failure is CancellationException && failure.message == "source stopped") { "Source $mode lost: $failure" }
                        }
                        check(stopped.single().cancellationToOutcomeNs != null && stopped.single().firstPublicationNs == null)
                    }
                    val entered = CompletableDeferred<Unit>()
                    val delayed = flow {
                        emit(pixels)
                        entered.await()
                        throw CancellationException("capture stopped")
                    }
                    val interrupted = runCatching {
                        stream.map(delayed, "pixels", "scores", 16, 16).collect {
                            entered.complete(Unit)
                            awaitCancellation()
                        }
                    }.exceptionOrNull()
                    check(interrupted is CancellationException && interrupted.message == "capture stopped")
                    currentCoroutineContext().ensureActive()
                    val traces = mutableListOf<StreamMetrics>()
                    val calls = stream.map(kotlinx.coroutines.flow.flowOf(pixels, pixels, pixels),
                        "pixels", "scores", 16, 16, queueItems = 1) { traces.add(it) }
                    check(calls.take(1).toList().size == 1)
                    check(traces.single().cancellationToOutcomeNs != null)
                    val all = calls.toList()
                    check(traces.size == 2 && traces.last().cancellationToOutcomeNs == null)
                    for (trace in traces) {
                        check(trace.firstPublicationNs != null)
                        for (queue in listOf(trace.input, trace.output)) {
                            check(queue.peakItems == 1L && queue.peakBytes == 16L && queue.accepted >= 1)
                        }
                    }
                    check(traces.last().input.accepted == 3L && traces.last().output.accepted == 3L)
                    check(all.size == 3 && all.all {
                        it.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f))
                    })
                }
            }
        }
        Model.inspect(root.path).use { model ->
            val upload = model.prepareUpload()
            runBlocking {
                withTimeout(15_000) {
                    val cancelled = runCatching {
                        val source = flow<TensorChunk> { throw CancellationException("upload stopped") }
                        upload.upload(source, "pixels", listOf("scores"), 16, 8, 16)
                    }.exceptionOrNull()
                    check(cancelled is CancellationException && cancelled.message == "upload stopped") {
                        "Upload cancellation lost: $cancelled"
                    }
                    for (offset in listOf(1L, 2L)) {
                        val chunks = kotlinx.coroutines.flow.flowOf(
                            TensorChunk(0, Tensor.floats(longArrayOf(2), floatArrayOf(-1f, 2f))),
                            TensorChunk(offset, Tensor.floats(longArrayOf(2), floatArrayOf(0f, 3f)))
                        )
                        try {
                            val result = upload.upload(chunks, "pixels", listOf("scores"), 16, 8, 16,
                                queueItems = 1)
                            check(offset == 2L && result.getValue("scores").toFloatArray()
                                .contentEquals(floatArrayOf(0f, 2f, 0f, 3f)))
                        } catch (e: NxrtException) {
                            check(offset == 1L && e.message.orEmpty().contains("resume at 2"))
                        }
                    }
                }
            }
        }
        val ranking = Model.inspect(root.path).use { it.prepareClassifier().classify(pixels) }
        check(ranking.indices.contentEquals(longArrayOf(3, 1, 0, 2)))
        Model.inspect(root.path).use { model ->
            val dynamic = model.prepareTensors(contract = "pkg.nxrt.classification")
            val result = dynamic.run(mapOf("input" to pixels), listOf("probabilities"))
            check(result.getValue("probabilities").toFloatArray().contentEquals(ranking.probabilities))
        }
        context.assets.open("publications.json").use { input ->
            root.resolve("inference_metadata.json").outputStream().use { input.copyTo(it) }
        }
        val records = Model.inspect(root.path).use { model ->
            check(model.descriptors.single().contract == "nxrt.publications")
            val journal = model.preparePublications()
            val feeds = mapOf("pixels" to pixels)
            try {
                journal.run(feeds, 5, 47)
                error("Oversized journal committed")
            } catch (error: NxrtException) {
                check(error.message.orEmpty().contains("before commit"))
            }
            journal.run(feeds, 5, 48)
        }
        check(records.map { it.kind } == listOf(Kind.MATERIALIZED, Kind.EVENT, Kind.REVISION, Kind.REVISION))
        check(records.map { it.output } == listOf("scores", "pulse", "draft", "draft"))
        check(records.map { it.operation } == listOf(Operation.REPLACE, Operation.NONE, Operation.APPEND, Operation.FINALIZE))
        check(records.none { it.provisional })
        check(records[1].sequence == 1uL && records[1].stream == "pulse")
        check(records[2].lineage == records[3].base && records[3].revision == 2uL)
        check(records[2].transaction == records[3].transaction && records[3].payload == null)
        records.take(3).forEach { check(it.payload!!.toFloatArray().contentEquals(floatArrayOf(0f, 2f, 0f, 3f))) }
        context.assets.open("revisions.json").use { input ->
            root.resolve("inference_metadata.json").outputStream().use { input.copyTo(it) }
        }
        val trace = Model.inspect(root.path).use { model ->
            model.preparePublications().run(mapOf("pixels" to pixels), 2, 16)
        }
        check(trace.map { it.kind } == listOf(Kind.REVISION, Kind.REVISION, Kind.COMMIT))
        check(trace.map { it.provisional } == listOf(true, true, false))
        check(trace.all { it.transaction == trace[2].transaction })
        check(trace[1].operation == Operation.FINALIZE && trace[2].payload == null)
        Model.inspect(root.path).use { model ->
            val live = model.preparePreview()
            for (proceed in listOf(false, true)) {
                val seen = mutableListOf<ULong>()
                val result = live.preview(mapOf("pixels" to pixels), 2, 16, 16) { row ->
                    check(row.kind == Kind.REVISION && row.provisional && row.output == "draft")
                    seen.add(row.transaction)
                    proceed
                }
                check(seen.size == (if (proceed) 2 else 1) && seen.all { it == result.transaction })
                when (val outcome = result.outcome) {
                    PreviewDecision.Committed -> check(proceed)
                    is PreviewDecision.Aborted -> {
                        check(!proceed && outcome.reason == PreviewDecision.Reason.CANCELLATION)
                        check(outcome.cursors.single().let { it.output == "draft" && it.head == 0uL })
                    }
                }
            }
        }
    } finally {
        root.deleteRecursively()
    }
}
