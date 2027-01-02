package ai.nxrt.playground

import ai.nxrt.CaptionUpdate
import ai.nxrt.Model
import ai.nxrt.Session
import ai.nxrt.inputPayloadChange
import ai.nxrt.tensorPayload
import androidx.compose.ui.geometry.Offset
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Test
import org.junit.Assert.assertEquals

class TensorEditorTest {
    @Test fun contextGrowth() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("attention", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("attention.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            val signature = Session.inspect(file.absolutePath).signature
            val past = checkNotNull(signature.inputs.single { it.name == "pk" }.shape)[2]
            val names = setOf("pk", "pv")
            val growth = signature.inputPayloadChange(names, mapOf(past to 0L), mapOf(past to 131072L))
            check(growth.before.inputBytes == 0L && growth.after.inputBytes == 2097152L)
            check(growth.deltaBytes == 2097152L)
            check(signature.inputPayloadChange(names, mapOf(past to 16L), mapOf(past to 8L)).deltaBytes == -128L)
            val unknown = signature.inputPayloadChange(names, emptyMap(), mapOf(past to Long.MAX_VALUE))
            check(unknown.before.inputs.first().unknown == ai.nxrt.TensorPayload.Unknown.Dimension)
            check(unknown.after.inputs.first().unknown == ai.nxrt.TensorPayload.Unknown.Overflow)
            check(unknown.deltaBytes == null)
            check(runCatching { signature.inputPayloadChange(emptySet(), emptyMap(), emptyMap()) }.isFailure)
            check(runCatching { signature.inputPayloadChange(setOf("pk", "absent"), emptyMap(), emptyMap()) }.isFailure)
        } finally {
            file.delete()
        }
    }

    @Test fun imageInput() = kotlinx.coroutines.runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val bitmap = context.photo(null)
        val rgb = bitmap.input().data
        val tensor = ai.nxrt.ConcurrencyLimiter(1).use { host -> context.normalized(bitmap, host) }
        check(tensor.shape.contentEquals(longArrayOf(1, 3, 224, 224)))
        val values = tensor.toFloatArray()
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        for (pixel in listOf(0, 25144, 50175)) {
            for (channel in 0..2) {
                val unit = (rgb[pixel * 3 + channel].toInt() and 255) / 255f
                val actual = values[channel * 224 * 224 + pixel]
                check(kotlin.math.abs(actual - (unit - mean[channel]) / std[channel]) < 1e-5f)
            }
        }
    }

    @Test fun packedPayloadDeclarations() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("payload", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("payload.onnx.textproto").use { input ->
                file.outputStream().use { input.copyTo(it) }
            }
            val signature = Session.inspect(file.absolutePath).signature
            val payload = signature.tensorPayload()
            check(payload.inputBytes == null && payload.outputBytes == 4L)
            check(payload.inputs.map { it.bytes } == listOf(2L, 3L, 4L, 0L, null, null))
            check(payload.inputs[4].unknown == ai.nxrt.TensorPayload.Unknown.ElementType)
            check(payload.inputs[5].unknown == ai.nxrt.TensorPayload.Unknown.Rank)
            check(signature.tensorPayload(includeInitializers = true).inputs.first().bytes == 4L)
        } finally {
            file.delete()
        }
    }

    @Test fun attachmentBounds() {
        val clip = Model.Port("float32", listOf(Model.Dimension.Fixed(1), Model.Dimension.Symbol("samples")), false)
        val huge = Model.Port("uint8", listOf(1L, 4096L, 4096L, 3L).map { Model.Dimension.Fixed(it) }, false)
        check(MediaInput.forPort(huge) == null)
        val form = WorkflowForm(Model.TensorPorts(mapOf("a" to clip, "b" to clip), emptyMap()))
        val first = ai.nxrt.Tensor(1, longArrayOf(1, 2), ByteArray(8))
        val second = ai.nxrt.Tensor(1, longArrayOf(1, 1), ByteArray(4))
        check(runCatching { form.bindings(mapOf("a" to first, "b" to second)) }.isFailure)
        val large = ai.nxrt.Tensor(1, longArrayOf(1, 500001), ByteArray(0))
        check(runCatching { form.bindings(mapOf("a" to large, "b" to large)) }.isFailure)
        val input = form.feeds(emptyMap(), mapOf(WorkflowForm.Axis("samples") to "2"), mapOf("a" to first))
        check(input["a"] === first && "b" !in input)
    }

    @Test fun workflowEstimate() {
        val batch = Model.Dimension.Symbol("batch")
        val extra = Model.Dimension.Symbol("extra")
        val inputs = mapOf(
            "x" to Model.Port("int64", listOf(batch, Model.Dimension.Any), true),
            "optional" to Model.Port("float32", listOf(extra), false)
        )
        val outputs = mapOf(
            "y" to Model.Port("float32", listOf(batch, Model.Dimension.Fixed(2)), null),
            "z" to Model.Port("float32", listOf(extra), null),
            "unknown" to Model.Port("float32", listOf(Model.Dimension.Any), null),
            "huge" to Model.Port("float64", listOf(Model.Dimension.Fixed(Long.MAX_VALUE)), null)
        )
        val form = WorkflowForm(Model.TensorPorts(inputs, outputs))
        val sizes = mapOf(WorkflowForm.Axis("batch") to "3", WorkflowForm.Axis("x", 1) to "5")
        val first = form.payload(emptyMap(), sizes, emptyMap(), listOf("y"))
        check(first.inputBytes == 120L && first.outputBytes == 24L)
        for (key in listOf("z", "unknown", "huge")) {
            check(form.payload(emptyMap(), sizes, emptyMap(), listOf(key)).outputBytes == null)
        }
        val supplied = form.payload(mapOf("optional" to "0"), sizes, emptyMap(), listOf("z"))
        check(supplied.inputBytes == 124L && supplied.outputBytes == 4L)
        val invalid = mapOf(WorkflowForm.Axis("batch") to "1000001")
        check(runCatching { form.payload(emptyMap(), invalid, emptyMap(), emptyList()) }.isFailure)
    }

    @Test fun workflowMedia() = kotlinx.coroutines.runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("media").toFile()
        try {
            runner.context.assets.open("graphless.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            ai.nxrt.Model.withInspected(root.absolutePath) { owner ->
                val ports = checkNotNull(owner.descriptors.single { it.entry == "media" }.tensors)
                val form = WorkflowForm(ports)
                val format = MediaInput.forPort(ports.inputs.getValue("pixels"))
                check(format is MediaInput.RGB && format.width == 160 && format.height == 96)
                val photo = runner.targetContext.photo(null, format).input()
                val pixels = mapOf("pixels" to photo)
                val model = owner.prepareTensors(entry = "media")
                val first = form.feeds(mapOf("pixels" to "ignored"), emptyMap(), pixels)
                val preview = model.run(first, listOf("preview", "wave"))
                check(preview.getValue("preview").data.contentEquals(photo.data))
                check(MediaInput.forPort(ports.inputs.getValue("audio")) == MediaInput.Waveform)
                val pcm = runner.targetContext.waveform(null)
                val both = pixels + ("audio" to pcm)
                check(runCatching { form.bindings(mapOf("pixels" to pcm)) }.isFailure)
                check(runCatching { form.feeds(emptyMap(), mapOf(WorkflowForm.Axis("samples") to "2"), both) }.isFailure)
                val second = form.feeds(emptyMap(), form.bindings(both), both)
                check(second.getValue("mask").shape.contentEquals(pcm.shape))
                val estimate = form.payload(emptyMap(), form.bindings(both), both, listOf("wave"))
                check(estimate.inputBytes == second.values.sumOf { it.data.size.toLong() })
                check(estimate.outputBytes == pcm.data.size.toLong())
                val wave = model.run(second, listOf("preview", "wave"))
                check(wave.getValue("preview").data.contentEquals(photo.data))
                check(wave.getValue("wave").data.contentEquals(pcm.data))
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun graphlessWorkflow() = kotlinx.coroutines.runBlocking {
        val root = java.nio.file.Files.createTempDirectory("graphless").toFile()
        try {
            InstrumentationRegistry.getInstrumentation().context.assets.open("graphless.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            ai.nxrt.Model.withInspected(root.absolutePath) { owner ->
                val model = owner.prepareTensors(entry = "echo")
                for (value in listOf(Long.MIN_VALUE, Long.MAX_VALUE)) {
                    val x = ai.nxrt.Tensor.longs(longArrayOf(1), longArrayOf(value))
                    val y = model.run(mapOf("x" to x), listOf("y")).getValue("y")
                    check(y.dtype == x.dtype && y.data.contentEquals(x.data))
                }
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun liveSubtitles() {
        var screen = LiveSubtitles().apply(CaptionUpdate.Draft(0, 1, "First"))
            .apply(CaptionUpdate.Draft(0, 2, "Revised")).apply(CaptionUpdate.Idle)
        assertEquals("Revised", screen.draft)
        screen = screen.apply(CaptionUpdate.Retract)
        assertEquals(null, screen.draft)
        for (i in 1L..4L) {
            screen = screen.apply(CaptionUpdate.Draft(i, i, "Pending"))
                .apply(CaptionUpdate.Commit(i, i + 1, i.toString()))
        }
        assertEquals(listOf("2", "3", "4"), screen.committed)
        assertEquals(null, screen.draft)
    }

    @Test fun videoCaption() = kotlinx.coroutines.runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("caption-workflow").toFile()
        try {
            for ((name, dest) in listOf("captions.json" to "inference_metadata.json",
                "captions.onnx.textproto" to "captions.onnx.textproto")) {
                runner.context.assets.open(name).use { java.nio.file.Files.copy(it, File(root, dest).toPath()) }
            }
            repeat(2) {
                Model.withInspected(root.absolutePath) { owner ->
                    val item = owner.workflowReport.inputInterfaces.single { it.videoCaption != null }
                    check(Scene.Captions.presents(item))
                    val model = owner.prepareVideoCaption(item.entry)
                    assertEquals("ase", model.capability.source)
                    assertEquals("en", model.capability.target)
                    assertEquals(2L, model.capability.maxTextBytes)
                    fun frame(vararg bytes: Byte) = ai.nxrt.Tensor(2, longArrayOf(1, 1, 2, 3), bytes)
                    val idle = frame(0, 0, 0, 0, 0, 0)
                    assertEquals(CaptionUpdate.Idle, model.push(idle, 0))
                    check(runCatching { model.push(idle, 0) }.exceptionOrNull()?.message?.contains("increasing") == true)
                    assertEquals(CaptionUpdate.Draft(1, 3, "A"), model.push(frame(1, 1, 3, 1, 65, -1), 3))
                    assertEquals(CaptionUpdate.Retract, model.push(frame(3, 0, 0, 0, 0, 0), 4))
                    assertEquals(CaptionUpdate.Commit(5, 9, "é"), model.push(frame(2, 5, 9, 2, -61, -87), 10, true))
                    check(runCatching { model.push(idle, 11) }.exceptionOrNull()?.message?.contains("ended") == true)
                }
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun promptDraft() {
        val points = PromptDraft().mark(Offset(-.1f, 0f), "Include")
            .mark(Offset.Zero, "Include").mark(Offset(1f, 1f), "Exclude")
        assertEquals(listOf(true, false), points.points.map { it.include })
        val pending = points.mark(Offset(1f, .75f), "Box").mark(Offset(1f, 0f), "Box")
        assertEquals(null, pending.box)
        val draft = pending.mark(Offset(.25f, 0f), "Box")
        assertEquals(null, draft.corner)
        assertEquals("points_box", draft.role)
        assertEquals(.25f, draft.box?.left)
        assertEquals(.75f, draft.box?.bottom)
    }

    @Test fun promptEdits() = kotlinx.coroutines.runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("prompts-workflow").toFile()
        try {
            runner.context.assets.open("prompts.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            runner.context.assets.open("prompts.onnx.textproto").use {
                java.nio.file.Files.copy(it, File(root, "prompts.onnx.textproto").toPath())
            }
            ai.nxrt.Model.withInspected(root.absolutePath) { owner ->
                val item = owner.workflowReport.inputInterfaces.single { it.promptable != null }
                assertEquals(Model.ImageTask.PROMPTABLE_SEGMENTATION, item.imageTask)
                val model = owner.preparePromptableSegmentation(item.entry)
                assertEquals(Model.Dimension.Fixed(1), model.capability.pointCounts["points"])
                val encoded = model.encode(ai.nxrt.Tensor(2, longArrayOf(1, 1, 2, 3), ByteArray(6)))
                val box = ai.nxrt.PromptImage.Box(0f, 0f, 1f, 1f)
                val first = encoded.edit(box = box)
                assertEquals(listOf(.75f, .75f), first.mask!!.toFloatArray().toList())
                val stale = runCatching { encoded.edit(box = box) }.exceptionOrNull()
                check(stale?.message?.contains("stale") == true)
                val point = ai.nxrt.PromptImage.Point(.25f, .125f, false)
                val second = first.edit(listOf(point), refine = true)
                assertEquals(listOf(.5f, .625f), second.mask!!.toFloatArray().toList())
                val third = second.edit(listOf(point.copy(include = true)), refine = true)
                assertEquals(listOf(.25f, .5f), third.mask!!.toFloatArray().toList())
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun semanticSegmentation() = kotlinx.coroutines.runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("categories-workflow").toFile()
        try {
            runner.context.assets.open("categories.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            runner.context.assets.open("categories.onnx.textproto").use {
                java.nio.file.Files.copy(it, File(root, "categories.onnx.textproto").toPath())
            }
            ai.nxrt.Model.withInspected(root.absolutePath) { owner ->
                val item = owner.workflowReport.inputInterfaces.single { it.semantic != null }
                assertEquals(ai.nxrt.Model.ImageTask.SEMANTIC_SEGMENTATION, item.imageTask)
                val model = owner.prepareSemanticSegmentation(item.entry)
                assertEquals(listOf("red", "green"), model.capability.labels)
                assertEquals(2L, model.capability.ignoreIndex)
                val photo = android.graphics.Bitmap.createBitmap(
                    intArrayOf(0xff080000.toInt(), 0xff000900.toInt(), 0xff000005.toInt(),
                        0xff000401.toInt(), 0xff040401.toInt(), 0xff010103.toInt()),
                    3, 2, android.graphics.Bitmap.Config.ARGB_8888)
                val classes = model.segment(photo.input())
                assertEquals(listOf(0L, 1L, 2L, 1L, 0L, 2L), classes.toLongArray().toList())
                val result = renderSemantic(photo, classes, model.capability)
                assertEquals(66, result.percent)
                assertEquals(listOf(2, 2), result.legend.map { it.count })
                assertEquals(photo.getPixel(2, 0), result.overlay.getPixel(2, 0))
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun typedWorkflow() = kotlinx.coroutines.runBlocking {
        val runner = InstrumentationRegistry.getInstrumentation()
        val root = java.nio.file.Files.createTempDirectory("typed-workflow").toFile()
        try {
            runner.context.assets.open("typed.json").use {
                java.nio.file.Files.copy(it, File(root, "inference_metadata.json").toPath())
            }
            runner.context.assets.open("typed.onnx.textproto").use {
                java.nio.file.Files.copy(it, File(root, "typed.onnx.textproto").toPath())
            }
            ai.nxrt.Model.withInspected(root.absolutePath) { owner ->
                val descriptor = owner.descriptors.single { it.tensors != null }
                val form = WorkflowForm(checkNotNull(descriptor.tensors))
                val feeds = form.feeds(mapOf("half" to "1.5, -2", "bf" to "1.00390625, 1.01171875",
                    "i16" to "-32768", "u16" to "65535", "u32" to "4294967295",
                    "u64" to "18446744073709551615"), emptyMap())
                check(feeds.getValue("half").data.contentEquals(byteArrayOf(0, 0x3e, 0, -64)))
                check(feeds.getValue("bf").data.contentEquals(byteArrayOf(-128, 0x3f, -126, 0x3f)))
                val model = owner.prepareTensors(entry = descriptor.entry)
                val outputs = model.run(feeds, form.ports.outputs.keys.sorted())
                check(outputs.size == 13)
                val subset = model.run(feeds, listOf("out_u64", "out_half"))
                check(subset.keys == setOf("out_half", "out_u64"))
                for (name in listOf("half", "u64")) {
                    check(subset.getValue("out_$name").data.contentEquals(feeds.getValue(name).data))
                }
                for ((name, input) in feeds) {
                    val output = outputs.getValue("out_$name")
                    check(output.dtype == input.dtype && output.data.contentEquals(input.data))
                }
            }
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun mixedFeeds() {
        val runner = InstrumentationRegistry.getInstrumentation()
        val file = File.createTempFile("typed", ".onnx.textproto", runner.targetContext.cacheDir)
        try {
            runner.context.assets.open("typed.onnx.textproto").use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
            val source = Session.inspect(file.absolutePath).signature
            check(editorSymbols(source) == listOf(-1L, -2L, -3L))
            Session.open(file.absolutePath).use { session ->
                val plan = session.signature()
                val sizes = mapOf(-1L to "1", -2L to "2", -3L to "3")
                val edits = mapOf("ids" to "9007199254740993, -2", "mask" to "true, 0", "lengths" to "2",
                    "image" to "255, 1, 2, 3, 4, 5", "delta" to "-128", "gain" to "1.25",
                    "half" to "-1.5, 2.0", "bf" to "1.25, 0.5", "double" to "1.0000000000000002",
                    "i16" to "-32768", "u16" to "65535", "u32" to "4294967295", "u64" to "18446744073709551615")
                val estimate = source.tensorPayload(sizes.mapValues { it.value.toLong() })
                check(source.tensorPayload().inputBytes == null)
                check(source.tensorPayload(mapOf(-1L to Long.MAX_VALUE, -2L to 2L)).inputBytes == null)
                check(runCatching { source.tensorPayload(mapOf(-1L to -1L)) }.isFailure)
                check(runCatching { source.tensorPayload(mapOf(-99L to 1L)) }.isFailure)
                check(!editorPayload(source, sizes).blocked)
                check(editorPayload(source, mapOf(-1L to "1000000")).blocked)
                check(editorPayload(source, mapOf(-1L to "")).blocked)
                check(source.tensorPayload(mapOf(-1L to 1L, -2L to 0L, -3L to 3L)).inputBytes == 47L)
                val inputs = feeds(source, plan, edits, sizes)
                check(estimate.inputBytes == inputs.values.sumOf { it.data.size.toLong() })
                check(inputs.getValue("ids").shape.contentEquals(longArrayOf(1, 2)))
                check(inputs.getValue("mask").shape.contentEquals(longArrayOf(1, 2)))
                check(inputs.getValue("image").shape.contentEquals(longArrayOf(3, 2)))
                check(inputs.getValue("gain").shape.isEmpty())
                val port = source.inputs.single { it.name == "image" }
                check(MediaInput.forPort(port) == null)
                val feed = MediaFeed(port, ai.nxrt.Tensor(2, longArrayOf(3, 2), ByteArray(6) { 42 }))
                check(feed.sizes == mapOf(-3L to "3"))
                val mixed = feeds(source, plan, edits, sizes, feed)
                check(mixed.getValue("ids").data.contentEquals(inputs.getValue("ids").data))
                check(mixed.getValue("image").data.contentEquals(feed.tensor.data))
                check(runCatching { feeds(source, plan, edits, sizes + (-3L to "2"), feed) }.isFailure)
                check(runCatching { MediaFeed(port, ai.nxrt.Tensor(2, longArrayOf(3, 1), ByteArray(3))) }.isFailure)
                val outputs = session.run(inputs, plan.outputs.map { it.name })
                check(estimate.outputBytes == outputs.values.sumOf { it.data.size.toLong() })
                for ((name, input) in inputs) {
                    val output = outputs.getValue("out_$name")
                    check(output.dtype == input.dtype && output.data.contentEquals(input.data))
                    val expected = if (name == "mask") "true, false" else edits.getValue(name)
                    check(EditorType.from(output.dtype)?.preview(output.data) == expected)
                }
                for ((name, bad) in mapOf("ids" to "1", "mask" to "1, 2", "lengths" to "2147483648",
                    "image" to "-1, 0, 1, 2, 3, 4", "delta" to "128", "gain" to "nan",
                    "half" to "65536, 1", "bf" to "3.4028235e38, 1", "double" to "Infinity",
                    "i16" to "32768", "u16" to "-1", "u32" to "4294967296", "u64" to "18446744073709551616")) {
                    check(runCatching { feeds(source, plan, mapOf(name to bad), sizes) }.isFailure)
                }
                check(runCatching { feeds(source, plan, emptyMap(), mapOf(-1L to "1000000")) }.isFailure)
                check(runCatching { feeds(source, plan, emptyMap(), mapOf(-2L to "-1")) }.isFailure)
                check(feeds(source, plan, emptyMap(), mapOf(-2L to "0")).getValue("ids").data.isEmpty())
            }
        } finally {
            file.delete()
        }
    }
}
