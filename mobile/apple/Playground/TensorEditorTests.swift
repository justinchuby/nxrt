#if DEBUG
import NXRT
import NXRTWorkflow
@testable import Playground
import XCTest

final class TensorEditorTests: XCTestCase {
  func testSamplerPreview() async throws {
    for tensor in [
      Tensor([0, 1], shape: [2]),
      Tensor([.nan], shape: [1, 1]),
      Tensor([1.1], shape: [1, 1, 1]),
      Tensor([0], shape: [1, 1, 1, 1]),
      try Tensor(int32: [1], shape: [1, 1]),
      Tensor(dataType: 1, shape: [Int64.max, 2], bytes: Data()),
      Tensor(Array(repeating: 0, count: 1_001_000), shape: [1001, 1000]),
    ] {
      let preview = await SamplePreview.make(tensor, seed: 42)
      XCTAssertTrue(preview.summary.contains("Seed 42 · " + String(describing: tensor.shape)))
      XCTAssertNil(preview.picture)
    }
    let image = await SamplePreview.make(Tensor([0, 0.5, 1], shape: [1, 3]), seed: 1)
    XCTAssertEqual(image.picture?.0.width, 3)
    XCTAssertEqual(image.picture?.1, 1)
  }

  func testWorkflowMedia() async throws {
    let source = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "graphless", withExtension: "json"))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("inference_metadata.json"))
    try await Model.withInspected(root) { owner in
      let ports = try XCTUnwrap(owner.descriptors.first { $0.entry == "media" }?.tensors)
      let form = WorkflowForm(ports: ports)
      let format = MediaFormat(try XCTUnwrap(ports.inputs["pixels"]))
      guard case .rgb(let w, let h) = format else { return XCTFail("Missing RGB picker") }
      XCTAssertEqual(w, 160)
      XCTAssertEqual(h, 96)
      let photo = try await Photo.load(nil, width: w, height: h)
      let pixels = ["pixels": photo.rgb]
      let model = try await owner.prepareTensors(entry: "media")
      let first = try form.feeds(["pixels": "ignored"], [:], media: pixels)
      let preview = try await model.run(first, outputs: ["preview", "wave"])
      XCTAssertEqual(preview["preview"]?.bytes, photo.rgb.bytes)
      XCTAssertEqual(MediaFormat(try XCTUnwrap(ports.inputs["audio"])), .waveform)
      let pcm = try Speech.waveform(Speech.resource("brother.wav"))
      let both = ["audio": pcm, "pixels": photo.rgb]
      XCTAssertThrowsError(try form.bindings(["pixels": pcm]))
      XCTAssertThrowsError(try form.feeds([:], [.symbol("samples"): "2"], media: both))
      let second = try form.feeds([:], form.bindings(both), media: both)
      XCTAssertEqual(second["mask"]?.shape, pcm.shape)
      let estimate = try form.payload([:], form.bindings(both), media: both, outputs: ["wave"])
      XCTAssertEqual(estimate.inputBytes, Int64(second.values.reduce(0) { $0 + $1.bytes.count }))
      XCTAssertEqual(estimate.outputBytes, Int64(pcm.bytes.count))
      let wave = try await model.run(second, outputs: ["preview", "wave"])
      XCTAssertEqual(wave["preview"]?.bytes, photo.rgb.bytes)
      XCTAssertEqual(wave["wave"]?.bytes, pcm.bytes)
    }
  }

  func testGraphlessWorkflow() async throws {
    let source = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "graphless", withExtension: "json"))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("inference_metadata.json"))
    try await Model.withInspected(root) { owner in
      let model = try await owner.prepareTensors(entry: "echo")
      for value in [Int64.min, Int64.max] {
        let x = try Tensor(int64: [value], shape: [1])
        let result = try await model.run(["x": x], outputs: ["y"])
        XCTAssertEqual(try result["y"]?.int64s(), [value])
      }
    }
  }

  #if targetEnvironment(simulator)
  func testVideoCameraFrames() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let file = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "videoFrames", withExtension: "json"))
    try FileManager.default.copyItem(at: file, to: root.appendingPathComponent("inference_metadata.json"))
    for front in [true, false] {
      let camera = LiveCamera(front: front)
      await camera.useSampleFrames()
      do {
        try await Model.withInspected(root) { owner in
          let driver = try await owner.prepareVideoCaption()
          var previous: Int64 = -1
          for index in 0..<3 {
            let frame = try await camera.nextFrame(.right)
            XCTAssertGreaterThan(frame.captureUs, previous)
            previous = frame.captureUs
            let event = try await driver.push(frame.photo.rgb, captureUs: previous, finalFrame: index == 2)
            XCTAssertEqual(event, .idle)
          }
        }
      } catch { await camera.stop(); throw error }
      await camera.stop()
    }
  }
  #endif

  func testLiveSubtitles() {
    var screen = LiveSubtitles()
    screen.apply(.draft(startUs: 0, endUs: 1, text: "First"))
    screen.apply(.draft(startUs: 0, endUs: 2, text: "Revised"))
    screen.apply(.idle)
    XCTAssertEqual(screen.draft, "Revised")
    screen.apply(.retract)
    XCTAssertNil(screen.draft)
    for i in 1...4 {
      screen.apply(.draft(startUs: Int64(i), endUs: Int64(i), text: "Pending"))
      screen.apply(.commit(startUs: Int64(i), endUs: Int64(i + 1), text: String(i)))
    }
    XCTAssertEqual(screen.committed, ["2", "3", "4"])
    XCTAssertNil(screen.draft)
  }

  func testVideoCaption() async throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    for (ext, name) in [("json", "inference_metadata.json"), ("onnx.textproto", "captions.onnx.textproto")] {
      let file = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "captions", withExtension: ext))
      try FileManager.default.copyItem(at: file, to: root.appendingPathComponent(name))
    }
    for _ in 0..<2 {
      try await Model.withInspected(root) { owner in
        let item = try XCTUnwrap(owner.workflowReport.inputInterfaces.first { $0.videoCaption != nil })
        XCTAssertTrue(Scenario.captions.presents(item))
        let model = try await owner.prepareVideoCaption(entry: item.entry)
        XCTAssertEqual(model.capability.languages.source, "ase")
        XCTAssertEqual(model.capability.languages.target, "en")
        XCTAssertEqual(model.capability.maxTextBytes, 2)
        func frame(_ bytes: [UInt8]) -> Tensor {
          Tensor(dataType: 2, shape: [1, 1, 2, 3], bytes: Data(bytes))
        }
        let idle = frame([0, 0, 0, 0, 0, 0])
        let first = try await model.push(idle, captureUs: 0)
        XCTAssertEqual(first, .idle)
        do {
          _ = try await model.push(idle, captureUs: 0)
          XCTFail("Accepted a duplicate timestamp")
        } catch { XCTAssertTrue(error.localizedDescription.contains("increasing")) }
        let draft = try await model.push(frame([1, 1, 3, 1, 65, 255]), captureUs: 3)
        XCTAssertEqual(draft, .draft(startUs: 1, endUs: 3, text: "A"))
        let retract = try await model.push(frame([3, 0, 0, 0, 0, 0]), captureUs: 4)
        XCTAssertEqual(retract, .retract)
        let final = try await model.push(frame([2, 5, 9, 2, 195, 169]), captureUs: 10, finalFrame: true)
        XCTAssertEqual(final, .commit(startUs: 5, endUs: 9, text: "é"))
        do {
          _ = try await model.push(idle, captureUs: 11)
          XCTFail("Accepted a frame after end of stream")
        } catch { XCTAssertTrue(error.localizedDescription.contains("ended")) }
      }
    }
  }

  func testPromptDraft() {
    var draft = PromptDraft()
    draft.mark(CGPoint(x: -0.1, y: 0), tool: 0)
    draft.mark(.zero, tool: 0)
    draft.mark(CGPoint(x: 1, y: 1), tool: 1)
    XCTAssertEqual(draft.points.map { $0.include }, [true, false])
    draft.mark(CGPoint(x: 1, y: 0.75), tool: 2)
    draft.mark(CGPoint(x: 1, y: 0), tool: 2)
    XCTAssertNil(draft.box)
    draft.mark(CGPoint(x: 0.25, y: 0), tool: 2)
    XCTAssertNil(draft.corner)
    XCTAssertEqual(draft.role, "points_box")
    XCTAssertEqual(draft.box?.left, 0.25)
    XCTAssertEqual(draft.box?.bottom, 0.75)
  }

  func testPromptEdits() async throws {
    let source = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "prompts", withExtension: "json"))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("inference_metadata.json"))
    let graph = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "prompts", withExtension: "onnx.textproto"))
    try FileManager.default.copyItem(at: graph, to: root.appendingPathComponent(graph.lastPathComponent))
    try await Model.withInspected(root) { owner in
      let item = try XCTUnwrap(owner.workflowReport.inputInterfaces.first { $0.promptable != nil })
      XCTAssertEqual(item.imageTask, .promptableSegmentation)
      let model = try await owner.preparePromptableSegmentation(entry: item.entry)
      XCTAssertEqual(model.capability.pointCounts["points"], .fixed(1))
      let rgb = Tensor(dataType: 2, shape: [1, 1, 2, 3], bytes: Data(count: 6))
      let encoded = try await model.encode(rgb)
      let box = PromptImage.Box(left: 0, top: 0, right: 1, bottom: 1)
      let first = try await encoded.edit(box: box)
      XCTAssertEqual(try first.mask?.floats(), [0.75, 0.75])
      do {
        _ = try await encoded.edit(box: box)
        XCTFail("Accepted stale edit")
      } catch { XCTAssertTrue(error.localizedDescription.contains("stale")) }
      let points = [PromptImage.Point(x: 0.25, y: 0.125, include: false)]
      let second = try await first.edit(points: points, refine: true)
      XCTAssertEqual(try second.mask?.floats(), [0.5, 0.625])
      let third = try await second.edit(points: [.init(x: 0.25, y: 0.125, include: true)], refine: true)
      XCTAssertEqual(try third.mask?.floats(), [0.25, 0.5])
    }
  }

  func testSemanticSegmentation() async throws {
    let source = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "categories", withExtension: "json"))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("inference_metadata.json"))
    let graph = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "categories", withExtension: "onnx.textproto"))
    try FileManager.default.copyItem(at: graph, to: root.appendingPathComponent(graph.lastPathComponent))
    try await Model.withInspected(root) { owner in
      let item = try XCTUnwrap(owner.workflowReport.inputInterfaces.first { $0.semantic != nil })
      XCTAssertEqual(item.imageTask, .semanticSegmentation)
      let model = try await owner.prepareSemanticSegmentation(entry: item.entry)
      XCTAssertEqual(model.capability.labels, ["red", "green"])
      XCTAssertEqual(model.capability.ignoreIndex, 2)
      let rgb = Tensor(dataType: 2, shape: [1, 2, 3, 3], bytes: Data([8,0,0, 0,9,0, 0,0,5, 0,4,1, 4,4,1, 1,1,3]))
      let classes = try await model.segment(rgb)
      XCTAssertEqual(try classes.int64s(), [0, 1, 2, 1, 0, 2])
      let result = try SegmentPhoto.render(rgb, classes: classes, capability: model.capability)
      XCTAssertEqual(result.percent, 66)
      XCTAssertEqual(result.legend.map { $0.count }, [2, 2])
      let overlay = try XCTUnwrap(result.images.first?.dataProvider?.data)
      XCTAssertEqual(Array((overlay as Data)[6..<9]), [0, 0, 5])
    }
  }

  func testTypedWorkflow() async throws {
    let source = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "typed", withExtension: "json"))
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: source, to: root.appendingPathComponent("inference_metadata.json"))
    let graph = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "typed", withExtension: "onnx.textproto"))
    try FileManager.default.copyItem(at: graph, to: root.appendingPathComponent(graph.lastPathComponent))
    try await Model.withInspected(root) { owner in
      let descriptor = try XCTUnwrap(owner.descriptors.first { $0.tensors != nil })
      let form = WorkflowForm(ports: try XCTUnwrap(descriptor.tensors))
      let feeds = try form.feeds(["half": "1.5, -2", "bf": "1.00390625, 1.01171875",
                                  "i16": "-32768", "u16": "65535", "u32": "4294967295",
                                  "u64": "18446744073709551615"], [:])
      XCTAssertEqual(feeds["half"]?.bytes, Data([0, 0x3e, 0, 0xc0]))
      XCTAssertEqual(feeds["bf"]?.bytes, Data([0x80, 0x3f, 0x82, 0x3f]))
      let model = try await owner.prepareTensors(entry: descriptor.entry)
      let outputs = try await model.run(feeds, outputs: form.ports.outputs.keys.sorted())
      XCTAssertEqual(outputs.count, 13)
      let subset = try await model.run(feeds, outputs: ["out_u64", "out_half"])
      XCTAssertEqual(Set(subset.keys), ["out_half", "out_u64"])
      XCTAssertEqual(subset["out_u64"]?.bytes, feeds["u64"]?.bytes)
      XCTAssertEqual(subset["out_half"]?.bytes, feeds["half"]?.bytes)
      for (name, input) in feeds {
        let output = try XCTUnwrap(outputs["out_" + name])
        XCTAssertEqual(output.dataType, input.dataType)
        XCTAssertEqual(output.bytes, input.bytes)
      }
    }
  }

  func testAttachmentBounds() throws {
    let source = #"""
    {"inputs":{
      "a":{"dtype":"float32","shape":[1,"samples"],"required":false},
      "b":{"dtype":"float32","shape":[1,"samples"],"required":false},
      "huge":{"dtype":"uint8","shape":[1,4096,4096,3],"required":false}
    },"outputs":{}}
    """#
    let form = WorkflowForm(ports: try JSONDecoder().decode(Model.Descriptor.TensorPorts.self, from: Data(source.utf8)))
    XCTAssertNil(MediaFormat(try XCTUnwrap(form.ports.inputs["huge"])))
    let first = Tensor([1, 2], shape: [1, 2])
    let second = Tensor([1], shape: [1, 1])
    XCTAssertThrowsError(try form.bindings(["a": first, "b": second]))
    let large = Tensor(dataType: 1, shape: [1, 500001], bytes: Data())
    XCTAssertThrowsError(try form.bindings(["a": large, "b": large]))
    let input = try form.feeds([:], [.symbol("samples"): "2"], media: ["a": first])
    XCTAssertEqual(input["a"]?.bytes, first.bytes)
    XCTAssertNil(input["b"])
  }

  func testWorkflowEstimate() throws {
    let source = #"""
    {"inputs":{"x":{"dtype":"int64","shape":["batch","Any"]},
               "optional":{"dtype":"float32","shape":["extra"],"required":false}},
     "outputs":{"y":{"dtype":"float32","shape":["batch",2]},
                "z":{"dtype":"float32","shape":["extra"]},
                "unknown":{"dtype":"float32","shape":["Any"]},
                "huge":{"dtype":"float64","shape":[9223372036854775807]}}}
    """#
    let form = WorkflowForm(ports: try JSONDecoder().decode(Model.Descriptor.TensorPorts.self, from: Data(source.utf8)))
    let sizes: [WorkflowForm.Axis: String] = [.symbol("batch"): "3", .independent("x", 1): "5"]
    let first = try form.payload([:], sizes, media: [:], outputs: ["y"])
    XCTAssertEqual(first.inputBytes, 120)
    XCTAssertEqual(first.outputBytes, 24)
    for key in ["z", "unknown", "huge"] {
      XCTAssertNil(try form.payload([:], sizes, media: [:], outputs: [key]).outputBytes)
    }
    let extra = try form.payload(["optional": "0"], sizes, media: [:], outputs: ["z"])
    XCTAssertEqual(extra.inputBytes, 124)
    XCTAssertEqual(extra.outputBytes, 4)
    XCTAssertThrowsError(try form.payload([:], [.symbol("batch"): "1000001"], media: [:], outputs: []))
  }

  func testWorkflowInputs() throws {
    let source = #"""
    {"inputs":{
      "a":{"dtype":"int64","shape":["batch","Any"],"required":true},
      "b":{"dtype":"float32","shape":["batch","Any"],"required":true},
      "c":{"dtype":"bool","shape":[],"required":false}
    },"outputs":{}}
    """#
    let form = WorkflowForm(ports: try JSONDecoder().decode(Model.Descriptor.TensorPorts.self, from: Data(source.utf8)))
    XCTAssertEqual(form.axes, [.symbol("batch"), .independent("a", 1), .independent("b", 1)])
    let inputs = try form.feeds(["a": "1,2"], [.symbol("batch"): "2", .independent("b", 1): "3"])
    XCTAssertEqual(inputs["a"]?.shape, [2, 1])
    XCTAssertEqual(inputs["b"]?.shape, [2, 3])
    XCTAssertNil(inputs["c"])
    XCTAssertEqual(try form.feeds(["c": "true"], [:])["c"]?.bytes, Data([1]))
    XCTAssertThrowsError(try form.feeds(["a": "1,2"], [:]))
    XCTAssertThrowsError(try form.feeds([:], [.symbol("batch"): "-2"]))
    XCTAssertThrowsError(try form.feeds([:], [.symbol("batch"): "500001"]))
  }

  func testContextGrowth() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "attention", withExtension: "onnx.textproto"))
    let signature = try await Session.inspect(url).signature
    let past = try XCTUnwrap(signature.inputs.first { $0.name == "pk" }?.shape?[2])
    let names: Set<String> = ["pk", "pv"]
    let growth = try signature.inputPayloadChange(names: names, from: [past: 0], to: [past: 131072])
    XCTAssertEqual(growth.before.inputBytes, 0)
    XCTAssertEqual(growth.after.inputBytes, 2097152)
    XCTAssertEqual(growth.deltaBytes, 2097152)
    let shrink = try signature.inputPayloadChange(names: names, from: [past: 16], to: [past: 8])
    XCTAssertEqual(shrink.deltaBytes, -128)
    let unknown = try signature.inputPayloadChange(names: names, from: [:], to: [past: Int64.max])
    XCTAssertEqual(unknown.before.inputs.first?.unknown, .dimension)
    XCTAssertEqual(unknown.after.inputs.first?.unknown, .overflow)
    XCTAssertNil(unknown.deltaBytes)
    XCTAssertThrowsError(try signature.inputPayloadChange(names: [], from: [:], to: [:]))
    XCTAssertThrowsError(try signature.inputPayloadChange(names: ["pk", "absent"], from: [:], to: [:]))
  }

  func testImageInput() async throws {
    let photo = try await Photo.load(nil)
    let tensor = try await photo.normalized(admission: ConcurrencyLimiter(limit: 1))
    XCTAssertEqual(tensor.shape, [1, 3, 224, 224])
    let values = try tensor.floats()
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]
    for pixel in [0, 25144, 50175] {
      for channel in 0..<3 {
        let unit = Float(photo.rgb.bytes[pixel * 3 + channel]) / 255
        XCTAssertEqual(values[channel * 224 * 224 + pixel], (unit - mean[channel]) / std[channel], accuracy: 1e-5)
      }
    }
  }

  func testMixedFeeds() async throws {
    let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "typed", withExtension: "onnx.textproto"))
    let source = try await Session.inspect(url).signature
    XCTAssertEqual(editorSymbols(source), [-1, -2, -3])
    let session = try await Session.load(url)
    let plan = try await session.signature()
    let sizes: [Int64: String] = [-1: "1", -2: "2", -3: "3"]
    let edits = ["ids": "9007199254740993, -2", "mask": "true, 0", "lengths": "2",
                 "image": "255, 1, 2, 3, 4, 5", "delta": "-128", "gain": "1.25",
                 "half": "-1.5, 2.0", "bf": "1.25, 0.5", "double": "1.0000000000000002",
                 "i16": "-32768", "u16": "65535", "u32": "4294967295", "u64": "18446744073709551615"]
    let estimate = try source.tensorPayload(sizes: [-1: 1, -2: 2, -3: 3])
    XCTAssertNil(try source.tensorPayload().inputBytes)
    XCTAssertNil(try source.tensorPayload(sizes: [-1: Int64.max, -2: 2]).inputBytes)
    XCTAssertThrowsError(try source.tensorPayload(sizes: [-1: -1]))
    XCTAssertThrowsError(try source.tensorPayload(sizes: [-99: 1]))
    XCTAssertFalse(EditorPayload(source, sizes).blocked)
    XCTAssertTrue(EditorPayload(source, [-1: "1000000"]).blocked)
    XCTAssertTrue(EditorPayload(source, [-1: ""]).blocked)
    XCTAssertEqual(try source.tensorPayload(sizes: [-1: 1, -2: 0, -3: 3]).inputBytes, 47)
    let inputs = try feeds(source, plan, edits, sizes)
    XCTAssertEqual(estimate.inputBytes, Int64(inputs.values.reduce(0) { $0 + $1.bytes.count }))
    XCTAssertEqual(inputs["ids"]?.shape, [1, 2])
    XCTAssertEqual(inputs["mask"]?.shape, [1, 2])
    XCTAssertEqual(inputs["image"]?.shape, [3, 2])
    XCTAssertEqual(inputs["gain"]?.shape, [])
    let port = try XCTUnwrap(source.inputs.first { $0.name == "image" })
    XCTAssertNil(MediaFormat(port))
    let feed = try MediaFeed(port, Tensor(dataType: 2, shape: [3, 2], bytes: Data(repeating: 42, count: 6)))
    XCTAssertEqual(feed.sizes, [-3: "3"])
    let mixed = try feeds(source, plan, edits, sizes, media: feed)
    XCTAssertEqual(mixed["ids"]?.bytes, inputs["ids"]?.bytes)
    XCTAssertEqual(mixed["image"]?.bytes, feed.tensor.bytes)
    XCTAssertThrowsError(try feeds(source, plan, edits, sizes.merging([-3: "2"]) { _, n in n }, media: feed))
    XCTAssertThrowsError(try MediaFeed(port, Tensor(dataType: 2, shape: [3, 1], bytes: Data(count: 3))))
    let outputs = try await session.run(inputs, outputs: plan.outputs.map(\.name))
    await session.close()
    XCTAssertEqual(estimate.outputBytes, Int64(outputs.values.reduce(0) { $0 + $1.bytes.count }))
    for (name, input) in inputs {
      let output = try XCTUnwrap(outputs["out_" + name])
      XCTAssertEqual(output.bytes, input.bytes)
      XCTAssertEqual(output.dataType, input.dataType)
      let type = try XCTUnwrap(EditorType(rawValue: output.dataType))
      XCTAssertEqual(type.preview(output.bytes), name == "mask" ? "true, false" : try XCTUnwrap(edits[name]))
    }
    for (name, bad) in ["ids": "1", "mask": "1, 2", "lengths": "2147483648",
                        "image": "-1, 0, 1, 2, 3, 4", "delta": "128", "gain": "nan",
                        "half": "65536, 1", "bf": "3.4028235e38, 1", "double": "Infinity",
                        "i16": "32768", "u16": "-1", "u32": "4294967296", "u64": "18446744073709551616"] {
      XCTAssertThrowsError(try feeds(source, plan, [name: bad], sizes))
    }
    XCTAssertThrowsError(try feeds(source, plan, [:], [-1: "1000000"]))
    XCTAssertThrowsError(try feeds(source, plan, [:], [-2: "-1"]))
    XCTAssertEqual(try feeds(source, plan, [:], [-2: "0"])["ids"]?.bytes.count, 0)
  }
}
#endif
