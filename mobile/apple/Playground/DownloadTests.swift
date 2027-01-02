#if DEBUG
import CryptoKit
import NXRT
import NXRTHub
import NXRTWorkflow
import PlaygroundKit
import NXRTModelSource
@testable import Playground
import XCTest

final class DownloadTests: XCTestCase {
  #if targetEnvironment(simulator)
  @MainActor
  func testCaptionSourceLifetime() async throws {
    let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: folder) }
    let host = try ConcurrencyLimiter(limit: 1)
    let installed = CaptionPlan.package({ folder }, "missing", 1024, segmented: true)
    let staged = CaptionPlan(title: "", help: "", limit: 1024, source: .staged { folder },
                             sampleAudio: { XCTFail("Unexpected sample load"); return [] })
    for plan in [installed, staged] {
      do {
        try await plan.run(admission: host, sample: false, timeline: { _ in },
                           ready: { _ in XCTFail("Unexpected microphone access") }, update: { _, _ in })
        XCTFail("An empty directory cannot provide captions")
      } catch {
        XCTAssertFalse(error is CancellationError)
      }
      if case .installed = plan.source {
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.path))
      }
    }
    XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
  }

  @MainActor
  func testExampleBindings() throws {
    let examples = Examples(for: nil)
    for (scene, folder, alias) in [(Scenario.story, "tiny", "text.json"),
                                   (.decision, "mnli", "pair.json"), (.voice, "mms", "vocab.json")] {
      let pins = try XCTUnwrap(examples[scene]).files
      let reversed = try HubSelection(pins[1], companions: [pins[0]], maxBytes: HubInstaller.ceiling)
      let files = try CatalogFiles(folder, reversed)
      XCTAssertEqual(files.aliases["model.onnx"]?.descriptor, pins[0].descriptor)
      XCTAssertEqual(files.aliases[alias]?.descriptor, pins[1].descriptor)
      let partial = try HubSelection(pins[0], companions: [], maxBytes: HubInstaller.ceiling)
      XCTAssertThrowsError(try CatalogFiles(folder, partial))
    }
    let story = try XCTUnwrap(examples[.story])
    XCTAssertThrowsError(try CatalogFiles("mnli", story))
  }

  @MainActor
  func testCaptionBindings() throws {
    func pins(_ name: String) throws -> [HubArtifact] {
      try HubSelection(descriptor: Data(contentsOf: Speech.resource(name)), maxBytes: HubInstaller.ceiling).files
    }
    func reversed(_ files: [HubArtifact]) throws -> HubSelection {
      try HubSelection(XCTUnwrap(files.last), companions: Array(files.dropLast().reversed()), maxBytes: HubInstaller.ceiling)
    }
    let nano = try pins("cohere.json")
    let aliases = try CatalogFiles("nanoFeatures", reversed(nano)).aliases
    func path(_ pin: HubArtifact?) throws -> String {
      try JSONDecoder().decode(HubFileLink.self, from: XCTUnwrap(pin).descriptor).filename
    }
    XCTAssertEqual(try path(aliases["tokenizer.json"]), "tokenizer.json")
    XCTAssertEqual(try path(aliases["alignment_tokenizer.json"]), "alignment_tokenizer/tokenizer.json")
    let live = try pins("starling.json")
    let catalog = try CatalogFiles("starlingEncoder", reversed(live))
    XCTAssertTrue(try path(catalog.aliases["encoder.onnx"]).hasPrefix("encoder-"))
    XCTAssertEqual(catalog.samples.map { $0.url.lastPathComponent }, ["zh.wav", "en.wav", "ja.wav"])
    XCTAssertThrowsError(try CatalogFiles("nanoFeatures", reversed(Array(nano.dropLast()))))
  }

  @MainActor
  func testCatalogCaptions() async throws {
    func snapshot(_ event: String) -> UInt64? {
      var heap = malloc_statistics_t()
      malloc_zone_statistics(nil, &heap)
      let memory = ProcessMemory.read()
      print("NXRT memory \(event) rss=\(memory.residentBytes ?? 0) footprint=\(memory.physicalFootprintBytes ?? 0) heapLive=\(heap.size_in_use) heapReserved=\(heap.size_allocated)")
      return memory.physicalFootprintBytes
    }
    let before = try XCTUnwrap(snapshot("start"))
    for cycle in 1...3 {
      try await checkCatalogCaptions()
      let after = try XCTUnwrap(snapshot("closed-\(cycle)"))
      XCTAssertLessThan(after, before + 128 * 1024 * 1024, "Check retained Q4 model storage after closing the worker")
    }
  }

  @MainActor
  private func checkCatalogCaptions() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("q4")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage the six verified caption assets.")
    func pins(_ name: String) throws -> HubSelection {
      try HubSelection(descriptor: Data(contentsOf: Speech.resource(name)), maxBytes: HubInstaller.ceiling)
    }
    let samples = URL.cachesDirectory.appendingPathComponent("nxrt-caption-samples")
    for pin in try CatalogFiles("starlingEncoder", pins("starling.json")).samples { _ = try pin.open(in: samples) }
    var lines = ""
    var text = ""
    func rssBytes() -> String { ProcessMemory.read().residentBytes.map(String.init) ?? "unknown" }
    let before = rssBytes()
    var start: ContinuousClock.Instant?
    var firstDraft: Duration?
    var firstFinal: Duration?
    var residentBytes: [UInt64?] = []
    var drafts = 0
    var finals = 0
    try await CaptionPlan.nano(pins("cohere.json"), root).run(admission: ConcurrencyLimiter(limit: 1),
                         sample: true, timeline: { lines = $0 }, ready: { _ in start = .now }) { value, metric in
      let elapsed = start?.duration(to: .now)
      if metric.hasPrefix("Draft") {
        drafts += 1
        if firstDraft == nil && !value.isEmpty { firstDraft = elapsed }
      }
      if metric.hasPrefix("Final") {
        if firstFinal == nil && !value.isEmpty { firstFinal = elapsed }
        residentBytes.append(ProcessMemory.read().residentBytes)
        finals += 1
        text = value
      }
    }
    func digest(_ value: String) -> String {
      SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
    }
    let after = rssBytes()
    let draft = try XCTUnwrap(firstDraft)
    let final = try XCTUnwrap(firstFinal)
    XCTAssertLessThan(draft, final)
    let rss = residentBytes.map { $0.map(String.init) ?? "unknown" }.joined(separator: ",")
    print("NXRT captions readyToDraftMs=\(draft / .milliseconds(1)) readyToFinalMs=\(final / .milliseconds(1)) beforeLoadRSSBytes=\(before) finalRSSBytes=\(rss) afterCloseRSSBytes=\(after)")
    XCTAssertEqual(drafts, 7)
    XCTAssertEqual(finals, 3)
    // Full UTF-8 transcript and timeline from the pinned three-language run.
    XCTAssertEqual(digest(text), "36bd8ff29312b18c68b6f1502d5b65be8f2ab4fad0032b8b05eb59927341465b")
    XCTAssertEqual(digest(lines), "bb8efd3a4750c8c289acf9139747693537b3b472c2bd1b2fe6cf72f54444b0f0")
    for word in ["研究", "lamps", "看板"] { XCTAssertTrue(text.contains(word), text) }
    XCTAssertTrue(lines.contains("00:") && lines.contains("lamps"), lines)
  }

  @MainActor
  func testStoryCompletion() async throws {
    let fixture = URL.cachesDirectory.appendingPathComponent("story")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: fixture.path), "Stage the pinned story model and tokenizer in the simulator cache.")
    // Exercise inspection under a real store lease while keeping the staged files reusable.
    let root = ModelStore.destination(in: URL.temporaryDirectory)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.copyItem(at: fixture, to: root)
    let stories = try XCTUnwrap(Examples(for: .story).story)
    var story = ""
    let host = try ConcurrencyLimiter(limit: 1)
    let choices = try await stories.inspect(root, host)
    XCTAssertEqual(Set(choices.map(\.name)), ["generate", "sample"])
    let choice = try XCTUnwrap(choices.first { $0.name == "generate" })
    let timing = try await stories.generate(root: root, admission: host, prompt: "Once upon a time", choice: choice) {
      story = $0
    }
    XCTAssertTrue(story.hasPrefix("Once upon a time, there was a little girl"), story)
    XCTAssertEqual(timing.arrivals.count, 32)
    XCTAssertGreaterThan(timing.prefillRate ?? 0, 0)
    XCTAssertEqual(timing.cacheSummary, "Logical feedback · 35 rows · 143360 B")
  }

  func testCancelStoryAndRetry() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("story")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage the story model and tokenizer.")
    let stories = try XCTUnwrap(Examples(for: .story).story)
    let host = try ConcurrencyLimiter(limit: 1)
    try await stories.files.withModel(root, maxLoadBytes: 16_000_000, admission: host) { model in
      let choice = try XCTUnwrap(model.generationChoices.first { $0.name == "generate" })
      XCTAssertEqual(choice.feedbackBytesPerRow, 4096)
      XCTAssertEqual(choice.feedbackBytes(consumedRows: 0), 0)
      XCTAssertNil(choice.feedbackBytes(consumedRows: choice.maxRows + 1))
      XCTAssertEqual(choice.budget(requestedOutput: 32).prompt, 64)
      let decoder = try await model.prepareGeneration(choice)
      func run(cancelAfter count: Int? = nil, revoke: Bool = false) async throws -> [TokenEvent] {
        let (metrics, trace) = AsyncStream<StreamMetrics>.makeStream(bufferingPolicy: .bufferingOldest(2))
        let (events, output) = AsyncStream<TokenEvent>.makeStream(bufferingPolicy: .bufferingOldest(33))
        let reader = Task {
          defer { output.finish(); trace.finish() }
          try await decoder.withGeneration(.text("Once upon a time"),
                                       maxNewTokens: 32, queueItems: 1, outputBytes: 4096,
                                       rendering: .withPrompt, onMetrics: { trace.yield($0) }) { stream in
            var delivered = 0
            for try await event in stream {
              delivered += 1
              output.yield(event)
              if revoke && count == nil && delivered == 7 {
                // Revocation alone must let an admitted stream finish.
                try host.setLimit(0)
                XCTAssertEqual(try host.snapshot().active, 1)
              }
              if delivered == count {
                try await Task.sleep(for: .seconds(30))
                XCTFail("Reader was never cancelled")
              }
            }
          }
        }
        defer { reader.cancel() }
        var result: [TokenEvent] = []
        for await event in events {
          XCTAssertEqual(choice.feedbackBytes(consumedRows: event.consumed), event.feedbackBytes)
          result.append(event)
          if result.count == count {
            // Allow the producer to exhaust its credit. Check the actual stall below.
            try await Task.sleep(for: .milliseconds(500))
            if revoke {
              try host.setLimit(0)
              let during = try host.snapshot()
              XCTAssertEqual(during.limit, 0)
              XCTAssertEqual(during.active, 1)
            }
            reader.cancel()
          }
        }
        do {
          try await reader.value
          XCTAssertNil(count)
        } catch is CancellationError {
          XCTAssertNotNil(count)
        }
        XCTAssertEqual(try host.snapshot().active, 0)
        var snapshots = metrics.makeAsyncIterator()
        let first = await snapshots.next()
        let settled = try XCTUnwrap(first)
        let extra = await snapshots.next()
        XCTAssertNil(extra)
        XCTAssertEqual(settled.output.peakItems, 1)
        XCTAssertTrue((1...4096).contains(settled.output.peakBytes))
        XCTAssertNotNil(settled.firstPublicationNs)
        XCTAssertEqual(settled.cancellationToOutcomeNs != nil, count != nil)
        XCTAssertEqual(result.count, count ?? 32)
        if let count {
          XCTAssertGreaterThan(settled.output.blockedAttempts, 0)
          XCTAssertEqual(settled.output.accepted, UInt64(count + 1))
        } else {
          XCTAssertEqual(settled.output.accepted, 32)
        }
        return result
      }
      let reference = try await run()
      let cases: [(Int?, Bool)] = [(1, false), (7, false), (1, true), (7, true), (nil, true)]
      for (count, revoke) in cases {
        let prefix = try await run(cancelAfter: count, revoke: revoke)
        if revoke {
          XCTAssertEqual(try host.snapshot().limit, 0)
          do {
            try await decoder.withGeneration(.text("Once upon a time"), maxNewTokens: 1) { events in
              for try await _ in events { XCTFail("Paused host published a token") }
            }
            XCTFail("Paused host admitted a new stream")
          } catch let error as NXRTError {
            XCTAssertTrue(error.message.contains("admission denied"), error.message)
          }
          XCTAssertEqual(try host.snapshot().active, 0)
          try host.setLimit(1)
        }
        let retry = try await run()
        for actual in [prefix, retry] {
          for (event, expected) in zip(actual, reference) {
            XCTAssertEqual(event.token, expected.token)
            XCTAssertEqual(event.text, expected.text)
            XCTAssertEqual(event.consumed, expected.consumed)
            XCTAssertEqual(event.feedbackBytes, expected.feedbackBytes)
            XCTAssertEqual(event.stopped, expected.stopped)
            XCTAssertEqual(event.changed, expected.changed)
          }
        }
      }
    }
  }

  @MainActor
  func testEntailment() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("decision")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage the pinned text pair model and tokenizer in the simulator cache.")
    let decision = try XCTUnwrap(Examples(for: .decision).decision)
    let host = try ConcurrencyLimiter(limit: 1)
    for (ticket, team) in [(billingTicket, "Billing"), ("My computer crashes when I open the app.", "Technical")] {
      let lines = try await decision.analyze(root: root, admission: host, ticket: ticket, claim: "The customer wants a refund.")
      XCTAssertEqual(lines.first, "Suggested team · " + team)
      XCTAssertTrue(lines[1].hasPrefix(team + " "))
      XCTAssertEqual(lines[1].components(separatedBy: " · ").count, 3)
      let changed = try await decision.analyze(root: root, admission: host, ticket: ticket, claim: "The customer is happy.")
      XCTAssertEqual(Array(changed.prefix(2)), Array(lines.prefix(2)))
    }
    do {
      _ = try await decision.analyze(root: root, admission: host, ticket: String(repeating: "word ", count: 128), claim: "test")
      XCTFail("The tokenizer must not truncate a long premise.")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("128"), error.localizedDescription)
    }
  }

  @MainActor
  func testTransducerCaptionPlan() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("transducer")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage the pinned transducer and WAVs.")
    let selection = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")),
                                     maxBytes: HubInstaller.ceiling)
    let catalog = try CatalogFiles("starlingEncoder", selection)
    let pins = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: pins, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: pins) }
    for (name, pin) in catalog.aliases {
      try FileManager.default.linkItem(at: root.appendingPathComponent(name), to: pin.file(in: pins))
    }
    for pin in catalog.samples {
      try FileManager.default.linkItem(at: root.appendingPathComponent(pin.url.lastPathComponent), to: pin.file(in: pins))
    }
    var text = ""
    try await CaptionPlan.starling(selection, pins).run(admission: ConcurrencyLimiter(limit: 1),
        sample: true, timeline: { _ in }, ready: { _ in }) { value, _ in text = value }
    for word in ["研究", "LIGHT", "看板"] { XCTAssertTrue(text.contains(word), text) }
  }

  @MainActor
  func testTransducer() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("transducer")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage the pinned transducer and WAVs on the simulator.")
    let files = ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"].map { (root.appendingPathComponent($0), $0) }
    let folder = try CaptionPlan.stage(files)
    defer { try? FileManager.default.removeItem(at: folder) }
    let invalid = try await Model.inspect(folder, maxLoadBytes: 300_000_000, admission: ConcurrencyLimiter(limit: 1))
    do {
      _ = try await invalid.prepareTransducer(entry: "missing-transducer")
      XCTFail("Unknown key selected a different transducer.")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("missing-transducer"), error.localizedDescription)
    }
    await invalid.close()
    let model = try await Model.inspect(folder, maxLoadBytes: 300_000_000, admission: ConcurrencyLimiter(limit: 1))
    do {
      XCTAssertEqual(model.captionInterface()?.transducer?.hop, 5120)
      XCTAssertNil(model.transducerCapability(entry: "missing-transducer"))
      XCTAssertEqual(model.transducerCapability()?.hop, 5120)
      let profile = try XCTUnwrap(model.transducerCapability(entry: "transducer"))
      XCTAssertEqual(profile.window, 7440)
      let recognizer = try await model.prepareTransducer()
      let samples = try ["zh", "en", "ja"].flatMap {
        try Speech.waveform(root.appendingPathComponent($0 + ".wav"), maxFrames: 240000).floats()
          + [Float](repeating: 0, count: 32000)
      }
      var reference: [String]?
      for size in [1600, 4093] {
        let source = AsyncStream<[Float]> { writer in
          for i in stride(from: 0, to: samples.count, by: size) {
            writer.yield(Array(samples[i..<min(i + size, samples.count)]))
          }
          writer.finish()
        }
        let deltas = try await recognizer.withSteps(source, sampleRate: 16000, maxWindowSamples: 32000,
                                                    lineBreakAfter: 30, queueItems: 1) { output in
          var deltas: [String] = []
          for try await step in output {
            XCTAssertEqual(step.flushing, deltas.count >= 100)
            deltas.append(step.delta)
          }
          XCTAssertEqual(deltas.count, 103)
          return deltas
        }
        if let reference { XCTAssertEqual(deltas, reference) }
        for word in ["研究", "LIGHT", "看板"] { XCTAssertTrue(deltas.joined().contains(word), deltas.joined()) }
        reference = deltas
      }
    } catch {
      await model.close()
      throw error
    }
    await model.close()
  }

  @MainActor
  func testAcousticWorkflow() async throws {
    let graph = URL.cachesDirectory.appendingPathComponent("catalog/nemo.onnx")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: graph.path), "Stage the pinned acoustic graph in the simulator cache.")
    let samples = try Speech.waveform(Speech.resource("brother.wav"))
    let host = try ConcurrencyLimiter(limit: 1)
    try await Speech.withCTC(graph, admission: host) { recognizer in
      let prefix = Tensor(Array(try samples.floats().prefix(16000)), shape: [1, 16000])
      _ = try await recognizer.transcribe(prefix, sampleRate: 16000)
      let result = try await recognizer.transcribe(samples, sampleRate: 16000)
      XCTAssertEqual(result, "where is my brother now")
    }
  }

  @MainActor
  func testCatalogTensors() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("catalog")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path), "Stage verified catalog graphs in the simulator cache.")
    let host = try ConcurrencyLimiter(limit: 1)
    func run(_ name: String, _ inputs: [String: Tensor], _ key: String, execution: Stage.Execution = .tensors) async throws -> Tensor {
      let graph = root.appendingPathComponent(name + ".onnx")
      let stage = try await Stage.load(name, graph, admission: host, execution: execution)
      do {
        let results = try await stage.run(inputs, outputs: [key])
        await stage.close()
        let value = try XCTUnwrap(results[key])
        XCTAssertTrue(try value.floats().allSatisfy(\.isFinite), name)
        return value
      } catch {
        await stage.close()
        throw error
      }
    }
    func zeros(_ shape: [Int64]) -> Tensor {
      Tensor([Float](repeating: 0, count: Int(shape.reduce(1, *))), shape: shape)
    }
    func compare(_ name: String, _ input: Tensor, _ scores: Tensor) async throws {
      let graph = root.appendingPathComponent(name + ".onnx")
      let ranking = try await Stage.withModel(name, graph, admission: host) { model in
        let classifier = try await model.prepareClassifier()
        return try await classifier.classify(input)
      }
      let logits = try scores.floats()
      XCTAssertEqual(ranking.indices.count, logits.count)
      XCTAssertEqual(ranking.indices.first, logits.indices.max(by: { logits[$0] < logits[$1] }).map { Int64($0) })
      XCTAssertEqual(ranking.probabilities.reduce(0, +), 1, accuracy: 0.00001)
      let result = try await Stage.withModel(name, graph, admission: host) { model in
        let dynamic = try await model.prepareTensors(contract: "pkg.nxrt.classification")
        return try await dynamic.run(["input": input], outputs: ["probabilities", "indices"])
      }
      XCTAssertEqual(try result["indices"]?.int64s(), ranking.indices)
      XCTAssertEqual(try result["probabilities"]?.floats(), ranking.probabilities)
    }
    let pixels = zeros([1, 1, 28, 28])
    let digit = try await run("mnist", ["image": pixels], "scores")
    try await compare("mnist", pixels, digit)
    XCTAssertEqual(digit.shape, [1, 10])
    let photo = try await Photo.load(nil)
    let input = try await photo.normalized(admission: host)
    let scores = try await run("mobilenet", ["input": input], "output")
    XCTAssertEqual(try scores.floats().count, 1000)
    try await compare("mobilenet", input, scores)
    let source = try await Photo.source(nil)
    try await Photo.withImageModel(root.appendingPathComponent("mobilenet.onnx"), admission: host) { classifier in
      let result = try await classifier.classify(source)
      XCTAssertEqual(result.preview.width, 224)
      XCTAssertEqual(result.preview.height, 224)
      XCTAssertTrue(result.subject?.contains("cat") == true || result.subject == "tabby", result.labels)
    }
    let recipe = try Speech.resource("workflows").appendingPathComponent("u2netp/input.onnx.textproto")
    let front = try await Session.load(recipe)
    var color = Data(count: 320 * 320 * 3)
    color[0] = 30
    color[1] = 60
    color[2] = 120
    let rgb = Tensor(dataType: 2, shape: [1, 320, 320, 3], bytes: color)
    let normalized = try await front.run(["rgb": rgb], outputs: ["input"])
    await front.close()
    let planes = try XCTUnwrap(normalized["input"]).floats()
    XCTAssertEqual(planes[0], (0.25 - 0.485) / 0.229, accuracy: 0.00001)
    XCTAssertEqual(planes[320 * 320], (0.5 - 0.456) / 0.224, accuracy: 0.00001)
    XCTAssertEqual(planes[2 * 320 * 320], (1 - 0.406) / 0.225, accuracy: 0.00001)
    let graph = root.appendingPathComponent("u2netp.onnx")
    let black = Tensor(dataType: 2, shape: [1, 320, 320, 3], bytes: Data(count: 320 * 320 * 3))
    let mask = try await Stage.withModel("u2netp", graph, admission: host) { model in
      let foreground = try await model.prepareForeground()
      let sample = try await foreground.segmentAligned(source.rgb)
      XCTAssertEqual(sample.canvas.shape, [1, 320, 320, 3])
      XCTAssertEqual(sample.canvas.bytes.prefix(960), Data(count: 960))
      XCTAssertEqual(sample.mask.shape, [1, 1, 320, 320])
      return try await foreground.segment(black)
    }
    let dynamic = try await Stage.withModel("u2netp", graph, admission: host) { model in
      let tensors = try await model.prepareTensors(contract: "pkg.nxrt.foreground")
      return try await tensors.run(["rgb": black], outputs: ["mask"])
    }
    XCTAssertEqual(mask.bytes, dynamic["mask"]?.bytes)
    XCTAssertEqual(mask.shape, [1, 1, 320, 320])
    XCTAssertTrue(try mask.floats().allSatisfy { (0...1).contains($0) })
    let pattern = try await run("kolam", ["noise": zeros([1, 100])], "picture")
    XCTAssertEqual(pattern.shape, [1, 64, 64])
    func ids(_ values: [Int64]) throws -> Tensor {
      try Tensor(int64: values, shape: [1, Int64(values.count)])
    }
    let text = try ["input_ids": ids([1, 2, 3]), "attention_mask": ids([1, 1, 1])]
    var pair = text
    pair["token_type_ids"] = try ids([0, 0, 1])
    let inputs = pair
    let logits = try await Stage.withModel("mnli", root.appendingPathComponent("mnli.onnx"), admission: host,
                                          sidecar: (root.appendingPathComponent("pair.json"), "pair.json")) { model in
      let output = try await model.prepareTensors().run(inputs, outputs: ["logits"])
      return try XCTUnwrap(output["logits"])
    }
    XCTAssertTrue(try logits.floats().allSatisfy(\.isFinite))
    XCTAssertEqual(logits.shape, [1, 3])
    let voice = root.appendingPathComponent("mms.onnx")
    let vocabulary = root.appendingPathComponent("vocab.json")
    let waveform = try await Stage.withModel("mms", voice, admission: host, sidecar: (vocabulary, "vocab.json")) { model in
      let synthesizer = try await model.prepareSynthesis()
      return try await synthesizer.synthesize("HelLo, world!")
    }
    XCTAssertEqual(waveform.sampleRate, 16000)
    let samples = try waveform.samples.floats()
    let peak = samples.lazy.map { abs($0) }.max() ?? 0
    XCTAssertFalse(try SpeechClip(waveform.samples, rate: waveform.sampleRate).samples.isEmpty,
                   "Waveform shape \(waveform.samples.shape), count \(samples.count), peak \(peak)")
  }

  @MainActor
  func testExampleVoice() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("catalog")
    let graph = root.appendingPathComponent("mms.onnx")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: graph.path), "Stage MMS and vocab.json.")
    let voice = try XCTUnwrap(Examples(for: .voice).voice)
    let pins = ModelStore.destination(in: URL.temporaryDirectory)
    try FileManager.default.createDirectory(at: pins, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: pins) }
    try FileManager.default.linkItem(at: graph, to: XCTUnwrap(voice.files.aliases["model.onnx"]).file(in: pins))
    try FileManager.default.linkItem(at: root.appendingPathComponent("vocab.json"), to: XCTUnwrap(voice.files.aliases["vocab.json"]).file(in: pins))
    let host = try ConcurrencyLimiter(limit: 1)
    let descriptor = try await voice.inspect(root: pins, admission: host)
    let capability = try XCTUnwrap(descriptor.synthesis)
    XCTAssertEqual(capability.maxUTF8Bytes, 100)
    XCTAssertEqual(capability.sampleRate, 16000)
    XCTAssertTrue(capability.lowercaseASCII)
    XCTAssertTrue(capability.alphabet.contains("a"))
    let clip = try await voice.render(root: pins, admission: host, text: "HelLo, world!")
    XCTAssertEqual(clip.rate, Int(capability.sampleRate))
    XCTAssertFalse(clip.samples.isEmpty)
  }

  func testOptionalExamples() throws {
    func read(_ name: String) throws -> Data {
      try Data(contentsOf: Speech.resource(name + ".json"))
    }
    let all = Examples(for: nil)
    XCTAssertEqual(all.unavailable, [])
    XCTAssertNotNil(all.starling)
    XCTAssertNotNil(all.voice)
    XCTAssertNotNil(all.decision)
    var reads: [String] = []
    let story = Examples(for: .story) { name in
      reads.append(name)
      return try read(name)
    }
    XCTAssertEqual(reads, ["tiny", "tiny_tokenizer"])
    XCTAssertNotNil(story.story)
    let incomplete = Examples(for: .audio) { name in
      if name == "tiny_tokenizer" { throw CocoaError(.fileNoSuchFile) }
      return try read(name)
    }
    XCTAssertEqual(incomplete.unavailable, [Scenario.story.rawValue])
    XCTAssertNil(incomplete.story)
    XCTAssertNotNil(incomplete[.audio])
    XCTAssertNotNil(incomplete.decision)
    let mixed = Examples(for: .story) { name in
      let data = try read(name)
      guard name == "tiny_tokenizer" else { return data }
      var pin = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
      pin["revision"] = String(repeating: "a", count: 40)
      return try JSONSerialization.data(withJSONObject: pin)
    }
    XCTAssertNil(mixed.story)
    XCTAssertNil(Examples(for: .captions) { _ in try read("tiny") }[.captions])
  }

  @MainActor
  func testExploreInterfaces() async throws {
    let directory = URL.cachesDirectory.appendingPathComponent("explore-fixtures")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: directory.path), "Stage the Explore packages.")
    let cases: [(String, Scenario)] = [
      ("mobilenet", .classify), ("u2netp", .segment), ("seed", .art), ("claim", .decision),
      ("voice", .voice), ("ctc", .audio), ("transducer", .captions)
    ]
    for (name, expected) in cases {
      let file = directory.appendingPathComponent(name + ".nxrtpackage")
      let report = try await Model.withInspected(file, maxLoadBytes: 512 << 20) { $0.workflowReport }
      let scenes = Scenario.allCases.filter { scene in report.inputInterfaces.contains(where: scene.presents) }
      XCTAssertEqual(scenes, [expected], name + " " + report.summary)
      XCTAssertTrue(report.generationChoices.isEmpty)
    }
  }

  @MainActor
  func testHow2SignDecode() async throws {
    try await compareClips("how2sign-decode", frames: 8, cases: [("frames.rgb", "tokens.i64")])
  }

  @MainActor
  func testHow2SignSentences() async throws {
    try await compareClips("how2sign-sentences", frames: 32, cases: (0..<12).map { ("\($0).rgb", "\($0).i64") })
  }

  @MainActor
  private func compareClips(_ fixture: String, frames: Int64, cases: [(String, String)]) async throws {
    let root = URL.cachesDirectory.appendingPathComponent(fixture)
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path))
    try await Model.withInspected(root.appendingPathComponent("workflow"), maxLoadBytes: 550_000_000) { owner in
      let model = try await owner.prepareTensors(entry: "translate")
      for (index, files) in cases.enumerated() {
        let rgb = Tensor(dataType: 2, shape: [frames, 128, 128, 3],
                         bytes: try Data(contentsOf: root.appendingPathComponent(files.0)))
        let expected = try Tensor(dataType: 7, shape: [1, 17],
                                  bytes: Data(contentsOf: root.appendingPathComponent(files.1))).int64s()
        let start = ContinuousClock.now
        let outputs = try await model.run(["rgb": rgb], outputs: ["tokens"])
        let result = try XCTUnwrap(outputs["tokens"])
        let actual = try result.int64s()
        print("How2Sign clip \(index) inference \(start.duration(to: .now))")
        XCTAssertEqual(result.shape, [1, 17])
        XCTAssertTrue(actual == expected, "Token mismatch on clip \(index)")
      }
    }
  }

  @MainActor
  func testHow2SignFrontend() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("how2sign-fixtures")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path))
    let rgb = Tensor(dataType: 2, shape: [8, 128, 128, 3],
                     bytes: try Data(contentsOf: root.appendingPathComponent("frames.rgb")))
    let expected = try Tensor(dataType: 1, shape: [1, 3, 1024],
                              bytes: Data(contentsOf: root.appendingPathComponent("expected.f32"))).floats()
    try await Model.withInspected(root.appendingPathComponent("workflow"), maxLoadBytes: 100_000_000) { owner in
      let model = try await owner.prepareTensors(entry: "encode")
      let outputs = try await model.run(["rgb": rgb], outputs: ["embeddings"])
      let result = try XCTUnwrap(outputs["embeddings"])
      XCTAssertEqual(result.shape, [1, 3, 1024])
      let actual = try result.floats()
      XCTAssertEqual(actual.count, expected.count)
      let errors = zip(actual, expected).map { abs($0 - $1) }
      XCTAssertTrue(errors.allSatisfy(\.isFinite))
      let maximum = try XCTUnwrap(errors.max())
      print("How2Sign maximum absolute error \(maximum)")
      XCTAssertLessThan(maximum, 0.001)
    }
  }

  @MainActor
  func testSemanticPackage() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("semantic-fixtures")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path))
    let rgb = try Photo(root.appendingPathComponent("rotated.png")).rgb
    XCTAssertEqual(rgb.bytes, try Data(contentsOf: root.appendingPathComponent("source.rgb")))
    let expected = try Data(contentsOf: root.appendingPathComponent("reference.u8")).map(Int64.init)
    let path = root.appendingPathComponent("segformer.nxrtpackage")
    try await Model.withInspected(path, maxLoadBytes: 20_000_000) { owner in
      let item = try XCTUnwrap(owner.workflowReport.inputInterfaces.first { $0.imageTask == .semanticSegmentation })
      let model = try await owner.prepareSemanticSegmentation(entry: item.entry)
      let classes = try await model.segment(rgb)
      let actual = try classes.int64s()
      XCTAssertEqual(classes.shape, [1, 128, 192])
      XCTAssertEqual(expected.count, actual.count)
      let result = try SegmentPhoto.render(rgb, classes: classes, capability: model.capability)
      XCTAssertTrue(result.legend.contains { $0.label == "sky" })
      let overlay = try XCTUnwrap(result.images[0].dataProvider?.data) as Data
      let mask = try XCTUnwrap(result.images[1].dataProvider?.data) as Data
      XCTAssertEqual(overlay.count, rgb.bytes.count)
      XCTAssertEqual(mask.count, rgb.bytes.count)
      let aligned = zip(overlay, zip(rgb.bytes, mask)).allSatisfy { output, inputs in
        Int(output) == (Int(inputs.0) + Int(inputs.1)) / 2
      }
      XCTAssertTrue(aligned, "Overlay must blend the class mask with the oriented photo at each pixel.")
      let correct = zip(actual, expected).filter { $0 == $1 }.count
      print("Semantic agreement \(correct)/\(expected.count)")
      XCTAssertGreaterThanOrEqual(correct * 100, expected.count * 99)
      for id in Set(expected) {
        let pairs = zip(actual, expected)
        let intersection = pairs.filter { $0 == id && $1 == id }.count
        let union = pairs.filter { $0 == id || $1 == id }.count
        let label = model.capability.labels[Int(id)]
        print("Semantic IoU \(label) \(intersection)/\(union)")
        XCTAssertGreaterThanOrEqual(intersection * 100, union * 95, label)
      }
    }
  }

  func testPackageVision() async throws {
    let root = URL.cachesDirectory.appendingPathComponent("vision-fixtures")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: root.path))
    let photo = try await Photo.source(nil)
    let host = try ConcurrencyLimiter(limit: 1)
    for name in ["mobilenet", "u2netp"] {
      let path = root.appendingPathComponent(name + ".nxrtpackage")
      let owner = try await Model.inspect(path, maxLoadBytes: 20000000, admission: host)
      let images = owner.descriptors.filter { $0.imageTask != nil }
      await owner.close()
      if name == "mobilenet" {
        let raw = try XCTUnwrap(owner.descriptors.first { $0.entry == "tensor_only" })
        XCTAssertEqual(raw.availability.status, "needs_preparation")
        XCTAssertNil(raw.imageTask)
      }
      if name == "mobilenet" {
        let ids = try XCTUnwrap(images.first { $0.entry == "unlabeled" })
        XCTAssertFalse(ids.hasClassLabels)
        let source = VisionSource.package({ path }, entry: ids.entry, limit: 20000000)
        try await source.withClassifier(admission: host) { classifier in
          let ranked = try await classifier.model.classifyImage(photo.rgb)
          XCTAssertTrue(ranked.labels.isEmpty)
          let first = try XCTUnwrap(ranked.ranking.indices.first)
          let result = try await classifier.classify(photo)
          XCTAssertNil(result.subject)
          XCTAssertTrue(result.labels.hasPrefix("Class \(first) ·"), result.labels)
          XCTAssertEqual(result.preview.width, 224)
        }
      }
      XCTAssertEqual(images.count, name == "mobilenet" ? 2 : 1)
      let item = try XCTUnwrap(images.first { $0.entry == "photo" })
      XCTAssertEqual(item.hasClassLabels, name == "mobilenet")
      XCTAssertEqual(item.entry, "photo")
      let source = VisionSource.package({ path }, entry: item.entry, limit: 20000000)
      switch try XCTUnwrap(item.imageTask) {
      case .classification:
        XCTAssertEqual(name, "mobilenet")
        try await source.withClassifier(admission: host) { classifier in
          let result = try await classifier.classify(photo)
          XCTAssertEqual(result.preview.width, 224)
          XCTAssertTrue(result.subject?.contains("cat") == true || result.subject == "tabby", result.labels)
        }
      case .promptableSegmentation, .semanticSegmentation: XCTFail("Unexpected class map for a binary mask or classifier fixture")
      case .foreground:
        XCTAssertEqual(name, "u2netp")
        let result = try await SegmentPhoto.predict(nil, source: source, admission: host)
        XCTAssertEqual(result.images.map { $0.width }, [320, 320, 320])
        XCTAssertTrue((1...99).contains(result.percent))
      }
    }
  }

  @MainActor
  func testPackageSpeechWindows() throws {
    func accepted(_ rate: Int, _ window: Int) throws -> Bool {
      let json = """
      {"sample_rate":\(rate),"window_samples":\(window),"overlap_samples":0,
       "languages":[],"modes":[],"default_mode":"default"}
      """
      return PackageSpeech.supports(try JSONDecoder().decode(SpeechCapability.self, from: Data(json.utf8)))
    }
    XCTAssertTrue(try accepted(8000, 480000))
    XCTAssertFalse(try accepted(8000, 480001))
    XCTAssertTrue(try accepted(48000, 960000))
    XCTAssertFalse(try accepted(48000, 960001))
    XCTAssertFalse(try accepted(192001, 64000))
    XCTAssertFalse(try accepted(16000, 0))
  }

  @MainActor
  func testAmbiguousCaptions() async throws {
    let path = URL.cachesDirectory.appendingPathComponent("multiple.nxrtpackage")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: path.path), "Stage the multiple caption fixture.")
    let host = try ConcurrencyLimiter(limit: 1)
    try await Model.withInspected(path, maxLoadBytes: 1024 * 1024 * 1024, admission: host) { model in
      do {
        _ = try await model.prepareUtterances(sampleRate: 16000, maxSamples: 960000)
        XCTFail("Choose a caption binding explicitly when multiple entries match.")
      } catch {
        XCTAssertTrue(error.localizedDescription.contains("2 utterance interfaces"), error.localizedDescription)
      }
      XCTAssertNil(model.captionInterface())
      XCTAssertNotNil(model.captionInterface(entry: "alternate")?.utterances)
      // The failed choice leaves the inspection usable.
      _ = try await model.prepareUtterances(entry: "alternate", sampleRate: 16000, maxSamples: 960000)
    }
  }

  @MainActor
  func testNamedSpeech() async throws {
    let path = URL.cachesDirectory.appendingPathComponent("paired.nxrtpackage")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: path.path), "Stage the paired fixture in the simulator app cache.")
    let limit = 1024 * 1024 * 1024
    let host = try ConcurrencyLimiter(limit: 1)
    let model = try await Model.inspect(path, maxLoadBytes: limit, admission: host)
    XCTAssertNil(model.speech)
    XCTAssertEqual(model.captionInterface()?.entry, "live")
    XCTAssertNil(model.captionInterface(entry: "listen"))
    let policy = try XCTUnwrap(model.captionInterface(entry: "live")?.utterances)
    XCTAssertEqual(policy.recognizer, "listen")
    XCTAssertNil(policy.requiredSamples(in: model.descriptors.filter { $0.entry != "listen" }))
    XCTAssertEqual(policy.requiredSamples(in: model.descriptors),
                   model.descriptors.first { $0.entry == "listen" }?.speech?.windowSamples)
    do {
      _ = try await model.prepareUtterances(entry: "missing", sampleRate: 16000, maxSamples: 960000)
      XCTFail("An explicit missing binding must never select a different interface.")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("missing"), error.localizedDescription)
    }
    do {
      _ = try await model.prepareUtterances(entry: "live", sampleRate: 16000, maxSamples: 240000)
      XCTFail("The utterance fits, but the recognizer window exceeds the host limit.")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("maxSamples"), error.localizedDescription)
    }
    XCTAssertThrowsError(try policy.open(sampleRate: 16000, maxSamples: 239999))
    let stream = try policy.open(sampleRate: 16000, maxSamples: 240000)
    XCTAssertEqual(stream.packetLimit, 800)
    let voice = [Float](repeating: 0.2, count: 800)
    for _ in 0..<19 { XCTAssertNil(try stream.push(voice)) }
    let draft = try XCTUnwrap(stream.push(voice))
    XCTAssertFalse(draft.final)
    XCTAssertEqual(draft.endExclusive, 16000)
    XCTAssertEqual(try stream.finish()?.final, true)
    XCTAssertEqual(model.speechCapability(entry: "first")?.defaultMode, "clean")
    XCTAssertNil(model.speechCapability(entry: "missing"))
    XCTAssertNil(model.speechCapability(entry: "live"))
    let selected = try XCTUnwrap(model.speechCapability(entry: "listen"))
    XCTAssertEqual(selected.defaultMode, "verbatim")
    XCTAssertFalse(selected.options(inputSampleRate: 16000).resample)
    let converted = selected.options(inputSampleRate: 48000)
    XCTAssertTrue(converted.resample)
    XCTAssertEqual(converted.sampleRate, 48000)
    XCTAssertEqual(converted.maxWindowSamples, selected.windowSamples)
    do {
      _ = try await model.prepareSpeech(entry: "missing-speech")
      XCTFail("Unknown speech entry selected another interface.")
    } catch {
      XCTAssertTrue(error.localizedDescription.contains("missing-speech"), error.localizedDescription)
    }
    await model.close()
    let audio = try Speech.resource("brother.wav")
    let text = try await PackageSpeech.transcribe(path, entry: "listen", audio: audio, admission: host,
                                                  limit: limit, language: "en", timing: true)
    XCTAssertTrue(text.localizedCaseInsensitiveContains("brother") && text.contains(" s]"), text)
    let inspected = try await Model.inspect(path, maxLoadBytes: limit, admission: host)
    let (speech, segment) = try await inspected.prepareUtterances(sampleRate: 16000, maxSamples: 960000)
    let samples = try Speech.waveform(audio).floats()
    let blocks = AsyncStream<[Float]> { stream in
      for i in stride(from: 0, to: samples.count, by: 417) {
        stream.yield(Array(samples[i..<min(i + 417, samples.count)]))
      }
      stream.finish()
    }
    var updates: [Utterances.Caption] = []
    try await segment.transcribe(blocks, with: speech, language: "en") { updates.append($0) }
    let first = try XCTUnwrap(updates.first)
    let last = try XCTUnwrap(updates.last)
    XCTAssertFalse(first.final)
    XCTAssertTrue(first.window.units?.isEmpty ?? true)
    XCTAssertEqual(first.start, last.start)
    XCTAssertTrue(last.final)
    XCTAssertEqual(updates.filter(\.final).count, 1)
    XCTAssertFalse(last.window.units?.isEmpty ?? true)
    XCTAssertTrue(last.window.transcript.localizedCaseInsensitiveContains("brother"))
    let interrupted = try policy.open(sampleRate: 16000, maxSamples: 960000)
    let failed = AsyncThrowingStream<[Float], Error> { stream in
      stream.yield([Float](repeating: 0.2, count: 12000))
      stream.finish(throwing: CancellationError())
    }
    do {
      try await interrupted.transcribe(failed, with: speech) { _ in XCTFail("Flushed interrupted input") }
      XCTFail("Lost capture failure")
    } catch is CancellationError {}
    await inspected.close()
    var recent = ""
    try await PackageSpeech.stream(path, entry: "listen", admission: host, limit: limit, language: "en",
                                   mode: nil, timing: true, sample: Speech.waveform(audio).floats(),
                                   ready: { _ in }, update: { recent = $0 })
    XCTAssertEqual(recent, text)
  }

  @MainActor
  func testPackageSpeechSourceRate() async throws {
    let path = URL.cachesDirectory.appendingPathComponent("speech.nxrtpackage")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: path.path), "Stage the speech fixture.")
    let audio = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".wav")
    defer { try? FileManager.default.removeItem(at: audio) }
    let original = try Speech.waveform(Speech.resource("brother.wav")).floats()
    // Preserve duration at 48 kHz and pad past the single-send 1 MiB limit.
    let samples = original.flatMap { [$0, $0, $0] } + [Float](repeating: 0, count: 4 * 48000)
    let clip = try SpeechClip(Tensor(samples, shape: [1, Int64(samples.count)]), rate: 48000)
    try clip.wav.write(to: audio)
    XCTAssertThrowsError(try Speech.waveform(audio))
    let recording = try Speech.recording(audio)
    XCTAssertEqual(recording.rate, 48000)
    XCTAssertEqual(recording.samples.count, samples.count)
    let text = try await PackageSpeech.transcribe(path, audio: audio, admission: ConcurrencyLimiter(limit: 1),
                                                 limit: 1 << 30, language: "en", timing: true)
    XCTAssertTrue(text.localizedCaseInsensitiveContains("brother"), text)
    XCTAssertTrue(text.contains(" s]"), text)
  }

  @MainActor
  func testPackageSpeech() async throws {
    let path = URL.cachesDirectory.appendingPathComponent("speech.nxrtpackage")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: path.path), "Stage the speech fixture in the simulator app cache.")
    let limit = 1024 * 1024 * 1024
    let host = try ConcurrencyLimiter(limit: 1)
    let inspected = try await Model.inspect(path, maxLoadBytes: limit, admission: host)
    let capability = inspected.speech
    await inspected.close()
    XCTAssertEqual(capability?.sampleRate, 16000)
    let audio = try Speech.resource("brother.wav")
    let plain = try await PackageSpeech.transcribe(path, audio: audio, admission: host, limit: limit)
    XCTAssertTrue(plain.localizedCaseInsensitiveContains("brother"), plain)
    XCTAssertFalse(plain.contains(" s]"))
    let text = try await PackageSpeech.transcribe(path, audio: audio, admission: host, limit: limit,
                                                   language: "en", mode: capability?.defaultMode, timing: true)
    XCTAssertTrue(text.contains(" s]"), text)
    var recent = ""
    try await PackageSpeech.stream(path, admission: host, limit: limit, language: "en", mode: nil,
                                   timing: true, sample: Speech.waveform(audio).floats(),
                                   ready: { _ in }, update: { recent = $0 })
    XCTAssertEqual(recent, text)
    XCTAssertTrue(text.localizedCaseInsensitiveContains("brother"), text)

    // Keep input open until the first complete window is published.
    let samples = try Speech.waveform(audio).floats()
    let profile = try XCTUnwrap(capability)
    let (packets, writer) = SpeechStream.Blocks.makeStream()
    writer.yield(samples)
    for start in stride(from: samples.count, to: profile.windowSamples, by: 1600) {
      writer.yield(Array(repeating: 0, count: min(1600, profile.windowSamples - start)))
    }
    let timeout = Task {
      try await Task.sleep(for: .seconds(60))
      writer.finish(throwing: LabError("No caption while the input was open."))
    }
    defer { timeout.cancel(); writer.finish() }
    let owner = try await Model.inspect(path, maxLoadBytes: limit, admission: host)
    var windows = 0
    do {
      _ = try await PackageSpeech.recognize(owner.prepareSpeech(), profile, packets, rate: 16000,
                                            language: "en", mode: nil, timing: false) { value in
        XCTAssertTrue(value.localizedCaseInsensitiveContains("brother"), value)
        windows += 1
        if windows == 1 {
          writer.yield(samples)
          writer.finish()
        }
      }
    } catch {
      await owner.close()
      throw error
    }
    await owner.close()
    XCTAssertEqual(windows, 2)
  }
  #endif

  @MainActor
  func testBundledWorkflow() async throws {
    let photo = try await Photo.load(nil)
    let input = try await photo.normalized(admission: ConcurrencyLimiter(limit: 1))
    XCTAssertEqual(input.shape, [1, 3, 224, 224])
    XCTAssertTrue(try input.floats().allSatisfy(\.isFinite))

    let stage = try await Photo.normalizer(ConcurrencyLimiter(limit: 1))
    do {
      let plane = 224 * 224
      for level: UInt8 in [0, 255] {
        let rgb = Tensor(dataType: 2, shape: [1, 224, 224, 3], bytes: Data(repeating: level, count: plane * 3))
        let results = try await stage.run(["rgb": rgb], outputs: ["input"])
        let pixels = try XCTUnwrap(results["input"]).floats()
        for channel in 0..<3 {
          let mean: Float = [0.485, 0.456, 0.406][channel]
          let scale: Float = [0.229, 0.224, 0.225][channel]
          XCTAssertEqual(pixels[channel * plane], (Float(level) / 255 - mean) / scale, accuracy: 1e-5)
        }
      }
    } catch {
      await stage.close()
      throw error
    }
    await stage.close()
  }

  @MainActor
  func testRemovalDrainsReaders() async throws {
    let fm = FileManager.default
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let root = directory.appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: directory) }
    let source = try XCTUnwrap(Bundle.main.url(forResource: "relu", withExtension: "onnx.textproto"))
    let model = root.appendingPathComponent("relu.onnx.textproto")
    try fm.copyItem(at: source, to: model)
    let files = ModelStore.shared
    try await files.withLease(root) {
      try await files.withLease(root) {
        try await files.remove(root)
        let visible = try await files.roots(in: directory)
        XCTAssertTrue(visible.isEmpty)
        do {
          try await files.withLease(root) { XCTFail("Admitted a new request after deletion") }
          XCTFail("Missing removal error")
        } catch is ModelStoreError {}
      }
      // The first reader can still open the graph after the second reader drains.
      let session = try await Session.load(model)
      let inputs = ["X": Tensor([-1, 0, 2, 3], shape: [1, 4])]
      let outputs = try await session.run(inputs, outputs: ["Y"])
      await session.close()
      XCTAssertEqual(try outputs["Y"]?.floats(), [0, 0, 2, 3])
    }
    XCTAssertTrue(try fm.contentsOfDirectory(atPath: directory.path).isEmpty)
  }

  @MainActor
  func testDeletionRecoveryAndCancellation() async throws {
    let fm = FileManager.default
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let root = directory.appendingPathComponent("ModelLab", isDirectory: true)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: directory) }
    let files = ModelStore.shared
    do {
      try await files.withLease(root) {
        try await files.remove(root)
        throw CancellationError()
      }
    } catch is CancellationError {}
    XCTAssertFalse(fm.fileExists(atPath: root.path))
    try fm.createDirectory(at: root, withIntermediateDirectories: false)
    try Data().write(to: directory.appendingPathComponent(".delete-ModelLab"))
    let visible = try await ModelStore.shared.roots(in: directory)
    XCTAssertTrue(visible.isEmpty)
    XCTAssertTrue(try fm.contentsOfDirectory(atPath: directory.path).isEmpty)
  }

  func testDeletionDrainsWriter() async throws {
    let fm = FileManager.default
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let store = ModelStore.shared
    let root = ModelStore.destination(in: directory)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: directory) }
    let alias = directory.appendingPathComponent("alias", isDirectory: true)
    try fm.createSymbolicLink(at: alias, withDestinationURL: directory)
    let other = alias.appendingPathComponent(root.lastPathComponent, isDirectory: true)
    try await store.setLimit(5, in: directory)
    let result = try await store.reserving(root, adding: 5) {
      do {
        try await store.reserving(other, adding: 0) { XCTFail("Duplicate writer") }
        XCTFail("Missing writer conflict")
      } catch is ModelStoreError {}
      try await store.remove(other)
      let roots = try await store.roots(in: directory)
      XCTAssertTrue(roots.isEmpty)
      XCTAssertTrue(FileManager.default.fileExists(atPath: root.path))
      let budget = try await store.budget(alias)
      XCTAssertEqual(budget.charged, 5)
      return 42
    }
    XCTAssertEqual(result, 42)
    XCTAssertFalse(fm.fileExists(atPath: root.path))
    let budget = try await store.budget(directory)
    XCTAssertEqual(budget.charged, 0)
  }

  func testQuotaReservationsAndDeletion() async throws {
    let fm = FileManager.default
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    let root = directory.appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
    let other = directory.appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
    try fm.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: directory) }
    let files = ModelStore.shared
    try Data("abc".utf8).write(to: root.appendingPathComponent("local.onnx"))
    try Data("metadata".utf8).write(to: root.appendingPathComponent("title"))
    try await files.setLimit(8, in: directory)
    let reopened = try await ModelStore.shared.budget(directory)
    XCTAssertEqual(reopened.limit, 8)
    XCTAssertEqual(reopened.charged, 3)
    do {
      try await files.reserving(root, adding: 5) {
        try Data("ab".utf8).write(to: root.appendingPathComponent("weights.bin"))
        let active = try await files.budget(directory)
        XCTAssertEqual(active.charged, 8)
        do {
          try await files.reserving(other, adding: 1) { XCTFail("Overcommit") }
          XCTFail("Missing quota error")
        } catch is ModelStoreError {}
        throw CancellationError()
      }
    } catch is CancellationError {}
    let partial = try await files.budget(directory)
    XCTAssertEqual(partial.charged, 5)
    try await files.withLease(root) {
      try await files.remove(root)
      let hidden = try await files.budget(directory)
      XCTAssertEqual(hidden.charged, 5)
      do {
        try await files.setLimit(4, in: directory)
        XCTFail("Released quota before the last reader closed")
      } catch is ModelStoreError {}
    }
    try await files.reserving(other, adding: 8) {}
    try await files.setLimit(nil, in: directory)
    let empty = try await files.budget(directory)
    XCTAssertEqual(empty.charged, 0)
    XCTAssertNil(empty.limit)
  }

  func testCompareOutputs() {
    func value(_ x: Float) -> Tensor { Tensor([x], shape: [1]) }
    XCTAssertTrue(CPUReference.matches(value(1.00005), value(1)))
    XCTAssertFalse(CPUReference.matches(value(1.001), value(1)))
    XCTAssertFalse(CPUReference.matches(value(.nan), value(.nan)))
    XCTAssertFalse(CPUReference.matches(value(1), Tensor([1], shape: [])))
    XCTAssertFalse(CPUReference.matches(Tensor(dataType: 2, shape: [1], bytes: Data([1])),
                                        Tensor(dataType: 2, shape: [1], bytes: Data([0]))))
  }

  func testPackageDirectoryHints() throws {
    for (name, graph) in [("external", true), ("chat", false)] {
      let url = try XCTUnwrap(Bundle.main.url(forResource: name, withExtension: "nxrtpackage"))
      let data = try Data(contentsOf: url)
      let hints = try PackagePreview(tail: data, totalBytes: UInt64(data.count))
      XCTAssertEqual(hints.hasManifest, graph)
      XCTAssertEqual(hints.metadataDocuments, graph ? 0 : 1)
      XCTAssertGreaterThan(hints.declaredBytes, 0)
      XCTAssertThrowsError(try PackagePreview(tail: data, totalBytes: UInt64(data.count + 1)))
    }
  }

  func testLargeModelBudget() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    // Relu([1]) followed by a 64 MiB unknown protobuf field. Create a sparse suffix.
    let header = try XCTUnwrap(Data(base64Encoded:
      "CAtCAhAdOjYKDAoBWBIBWSIEUmVsdRIEdGVzdFoPCgFYEgoKCAgBEgQKAggBYg8KAVkSCgoICAESBAoCCAGiBoCAgCA="))
    let size = HubInstaller.limit + UInt64(header.count)
    let descriptor = """
      {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
       "filename":"large.onnx","bytes":\(size),"sha256":"d3768241330bf0ee9d34558c4c50d40aff347bb16c5f16a2eb6955ed259b2d16"}
      """
    let pin = try HubArtifact(descriptor: Data(descriptor.utf8), maxBytes: size)
    let store = HubInstaller(directory: directory)
    let paused = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await store.install(pin, companions: [], progress: nil, budget: size)
    }
    do {
      _ = try await paused.value
      XCTFail("Cancelled install was published")
    } catch is CancellationError {}
    let items = try await store.list()
    let item = try XCTUnwrap(items.first)
    let saved = try XCTUnwrap(item.files.first)
    let cache = item.id.appendingPathComponent(".transfers")
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    let part = saved.file(in: cache).appendingPathExtension("\(size).part")
    try header.write(to: part)
    let handle = try FileHandle(forWritingTo: part)
    try handle.truncate(atOffset: size)
    try handle.close()
    do {
      _ = try await store.install(saved, companions: [], progress: nil)
      XCTFail("Resume bypassed the current model limit")
    } catch let error as HubError {
      XCTAssertTrue(error.message.contains("model limit"))
    }
    let root = try await store.install(saved, companions: [], progress: nil, budget: size)
    let path = try saved.open(in: root)
    do {
      _ = try await Session.inspect(path, maxLoadBytes: Int(HubInstaller.limit))
      XCTFail("Inspection bypassed the graph limit")
    } catch is NXRTError {}
    let source = try await Session.inspect(path, maxLoadBytes: Int(size))
    XCTAssertEqual(source.irVersion, 11)
    let session = try await Session.load(path, maxLoadBytes: Int(size))
    let outputs = try await session.run(["X": Tensor([-3], shape: [1])], outputs: ["Y"])
    await session.close()
    XCTAssertEqual(try outputs["Y"]?.floats(), [0])
  }

  private actor PausedSource: ModelSource {
    nonisolated let filename = "model.onnx"
    let pin: HubArtifact
    var calls = 0
    var ready = false
    init(_ pin: HubArtifact) { self.pin = pin }
    func release() { ready = true }

    func stage(in directory: URL, policy: StagingPolicy, progress: @escaping TransferProgress) async throws -> URL {
      calls += 1
      progress(1, 3)
      while !ready { try await Task.sleep(for: .milliseconds(5)) }
      let path = pin.file(in: directory)
      try Data("abc".utf8).write(to: path)
      return try pin.open(in: directory)
    }
  }

  func testSharedDownload() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let json = """
      {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"model.onnx","bytes":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
      """
    let pin = try HubArtifact(descriptor: Data(json.utf8), maxBytes: 3)
    let source = PausedSource(pin)
    let store = HubInstaller(directory: directory) { _ in source }
    try await ModelStore.shared.setLimit(3, in: directory)
    // The final subscriber leaving should pause the worker and retain its journal.
    let only = Task { try await store.install(pin, companions: [], progress: nil) }
    for _ in 0..<500 {
      if await source.calls == 1 { break }
      try await Task.sleep(for: .milliseconds(5))
    }
    only.cancel()
    do {
      _ = try await only.value
      XCTFail("Published a cancelled transfer")
    } catch is CancellationError {}
    for _ in 0..<500 {
      if try await ModelStore.shared.budget(directory).charged == 0 { break }
      try await Task.sleep(for: .milliseconds(5))
    }
    let pending = try await store.list()
    XCTAssertEqual(pending.count, 1)
    // A different encoder may serialize an identical pin differently after a restart.
    let restored = try HubArtifact(descriptor: Data((" " + json).utf8), maxBytes: 3)
    let first = Task { try await store.install(restored, companions: [], progress: nil) }
    defer { first.cancel() }
    for _ in 0..<500 {
      if await source.calls == 2 { break }
      try await Task.sleep(for: .milliseconds(5))
    }
    let progress = Progress(totalUnitCount: 3)
    let other = HubInstaller(directory: directory) { _ in source }
    let second = Task { try await other.install(try HubSelection(pin, maxBytes: 3), progress: progress) }
    defer { second.cancel() }
    for _ in 0..<500 {
      if progress.completedUnitCount == 1 { break }
      try await Task.sleep(for: .milliseconds(5))
    }
    XCTAssertEqual(progress.completedUnitCount, 1)
    do {
      _ = try await store.install(pin, companions: [], progress: nil, budget: 2)
      XCTFail("Joining bypassed a lower budget")
    } catch is HubError {}
    let changed = json.replacingOccurrences(of: "ba7816", with: "aa7816")
    let conflict = try HubArtifact(descriptor: Data(changed.utf8), maxBytes: 3)
    do {
      _ = try await store.install(conflict, companions: [], progress: nil)
      XCTFail("Joined a different integrity pin")
    } catch is HubError {}
    first.cancel()
    do {
      _ = try await first.value
      XCTFail("Cancelled subscriber received a result")
    } catch is CancellationError {}
    await source.release()
    let root = try await second.value
    let calls = await source.calls
    XCTAssertEqual(calls, 2) // one paused transfer, then one shared retry
    XCTAssertEqual(progress.completedUnitCount, 3)
    XCTAssertEqual(try Data(contentsOf: pin.open(in: root)), Data("abc".utf8))
    let installed = try await ModelStore.shared.roots(in: directory)
    XCTAssertEqual(installed, [root])
    let bytes = try await HubSelection.withInstalled(in: root, maxBytes: 3) { paths in
      try await ModelStore.shared.remove(root)
      return try Data(contentsOf: paths[0])
    }
    XCTAssertEqual(bytes, Data("abc".utf8))
    XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
  }

  func testLocalInstallation() async throws {
    let fm = FileManager.default
    let directory = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: directory) }
    let input = directory.appendingPathComponent("original.onnx")
    try Data("abc".utf8).write(to: input)
    let policy = StagingPolicy(maxBytes: 3)
    for name in ["other.ONNX", "new.nxrtpackage", "example.onnx.textproto"] {
      let root = try await ModelStore.shared.installLocal(LocalFileSource(input), in: directory, as: name, policy: policy)
      let file = try ModelStore.localFile(in: root)
      XCTAssertEqual(file.lastPathComponent, name)
      XCTAssertEqual(try Data(contentsOf: file), Data("abc".utf8))
      let extra = root.appendingPathComponent("other.nxrtpackage")
      try Data("d".utf8).write(to: extra)
      XCTAssertThrowsError(try ModelStore.localFile(in: root))
      try fm.removeItem(at: extra)
      try fm.removeItem(at: file)
      XCTAssertThrowsError(try ModelStore.localFile(in: root))
      try fm.createSymbolicLink(at: file, withDestinationURL: input)
      XCTAssertThrowsError(try ModelStore.localFile(in: root))
      try await ModelStore.shared.remove(root)
    }
    do {
      _ = try await ModelStore.shared.installLocal(LocalFileSource(input), in: directory, as: "../escape.onnx", policy: policy)
      XCTFail("Accepted a path outside the staging directory")
    } catch is ModelStoreError {}
    XCTAssertEqual(try fm.contentsOfDirectory(atPath: directory.path), ["original.onnx"])
  }

  func testModelEntrypoints() throws {
    let digest = String(repeating: "b", count: 64)
    let listing = """
      [{"name":"assets/tokenizer.json","bytes":1,"sha256":"\(digest)"},
       {"name":"nested/model.ONNX","bytes":7,"sha256":"\(digest)"},
       {"name":"model.onnx.data","bytes":2,"sha256":"\(digest)"},
       {"name":"pkg.NxRtPackage","bytes":4,"sha256":"\(digest)"},
       {"name":"large.onnx","bytes":2147483649,"sha256":"\(digest)"},
       {"name":"other.nxrtpackage","bytes":1}]
      """
    let files = try JSONDecoder().decode([HubFile].self, from: Data(listing.utf8))
    let models = HubStorageCandidate.rankModels(files, modelLimit: HubInstaller.ceiling, availableBytes: 100, library: nil)
    XCTAssertEqual(models.map { $0.file.name }, ["pkg.NxRtPackage", "nested/model.ONNX", "other.nxrtpackage", "large.onnx"])
    XCTAssertEqual(models[2].restriction, .missingDigest)
    XCTAssertEqual(models[3].restriction, .formatLimit)
    for invalid in ["config.json", "model.onnx.data", "weights.zip", "model.onnx/", ".onnx"] {
      XCTAssertNil(ModelFileFormat(filename: invalid))
    }
  }

  func testStorageCandidates() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let store = ModelStore.shared
    try await store.setLimit(8, in: directory)
    let digest = String(repeating: "b", count: 64)
    let listing = """
      [{"name":"large","bytes":9,"sha256":"\(digest)"},{"name":"missing","bytes":1},
       {"name":"small","bytes":3,"sha256":"\(digest)"},{"name":"other","bytes":3,"sha256":"\(digest)"},
       {"name":"huge","bytes":18446744073709551615,"sha256":"\(digest)"}]
      """
    let files = try JSONDecoder().decode([HubFile].self, from: Data(listing.utf8))
    let root = ModelStore.destination(in: directory)
    let budget = try await store.reserving(root, adding: 5) { try await store.budget(directory) }
    let ranked = HubStorageCandidate.rank(files, modelLimit: 7, availableBytes: 6, library: budget)
    XCTAssertEqual(ranked.map { $0.file.name }, ["small", "other", "large", "huge", "missing"])
    XCTAssertEqual(ranked[0].status, .estimatedFit)
    XCTAssertEqual(ranked[2].status, .overBudget)
    XCTAssertEqual(ranked[2].quotaShortfall, 6)
    XCTAssertEqual(ranked[2].modelShortfall, 2)
    XCTAssertNil(ranked[3].peakPayloadBytes)
    XCTAssertEqual(ranked[4].restriction, .missingDigest)
    let json = """
      {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"large","bytes":9,"sha256":"\(digest)"}
      """
    let large = try HubArtifact(descriptor: Data(json.utf8), maxBytes: 9)
    let report = try large.inspectInstall(availableBytes: 6)
    let small = try HubArtifact(descriptor: Data("""
      {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"small","bytes":3,
       "sha256":"\(String(repeating: "c", count: 64))"}
      """.utf8), maxBytes: 3)
    let ordered = try HubSelection(large, companions: [small], maxBytes: 12)
    let reversed = try HubSelection(small, companions: [large], maxBytes: 12)
    let grouped = HubStorageEstimate(ordered, modelLimit: 10, availableBytes: 17, library: budget)
    XCTAssertEqual(grouped.bytes, 12)
    XCTAssertEqual(grouped.peakPayloadBytes, 18)
    XCTAssertEqual(grouped.diskShortfall, 1)
    XCTAssertEqual(grouped.quotaShortfall, 9)
    XCTAssertEqual(grouped.modelShortfall, 2)
    XCTAssertEqual(grouped.status, .overBudget)
    XCTAssertTrue(grouped.explanation.contains("Needs 9 B more quota"))
    let missing = HubStorageEstimate(reversed, modelLimit: 12, availableBytes: nil, library: nil)
    XCTAssertEqual(missing.peakPayloadBytes, 21)
    XCTAssertEqual(missing.status, .unknown)
    XCTAssertNil(missing.diskShortfall)
    XCTAssertNil(missing.quotaShortfall)
    XCTAssertEqual(ranked[2].diskShortfall, report.shortfallBytes)
    XCTAssertEqual(ranked[2].peakPayloadBytes, report.peakPayloadBytes)
    let unknown = HubStorageCandidate.rank(files, modelLimit: 10, availableBytes: nil, library: nil)
    XCTAssertEqual(unknown[0].status, .unknown)
    XCTAssertNil(unknown[0].quotaShortfall)
    try await store.setLimit(nil, in: directory)
    let unlimited = try await store.budget(directory)
    let refreshed = HubStorageEstimate(ordered, modelLimit: 12, availableBytes: 18, library: unlimited)
    XCTAssertEqual(refreshed.status, .estimatedFit)
    XCTAssertEqual(HubStorageEstimate(large, modelLimit: 10, availableBytes: 6, library: unlimited).diskShortfall,
                   report.shortfallBytes)
    let changed = HubStorageCandidate.rank(files, modelLimit: 10, availableBytes: 18, library: unlimited) { _ in 10 }
    XCTAssertEqual(changed[2].status, .estimatedFit)
    XCTAssertEqual(changed.last?.restriction, .formatLimit)
  }

  private struct RevisionSource: ModelSource {
    let artifact: HubArtifact
    let model: HubArtifact
    let payload: Data
    let interrupt: Bool
    let corrupt: Bool
    var filename: String { artifact.url.lastPathComponent }

    func stage(in directory: URL, policy: StagingPolicy, progress: @escaping TransferProgress) async throws -> URL {
      let companion = filename == "config.json"
      if companion && interrupt { throw URLError(.networkConnectionLost) }
      try (companion ? Data("{}".utf8) : payload).write(to: artifact.file(in: directory))
      if companion && corrupt { try Data(count: payload.count).write(to: model.file(in: directory)) }
      return try artifact.open(in: directory)
    }
  }

  func testOfflineHubWorkflow() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = try XCTUnwrap(Bundle.main.url(forResource: "chat", withExtension: "nxrtpackage"))
    let bytes = try Data(contentsOf: url)
    let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    let json = """
      {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"chat.nxrtpackage",
       "bytes":\(bytes.count),"sha256":"\(digest)"}
      """
    let pin = try HubArtifact(descriptor: Data(json.utf8), maxBytes: HubInstaller.limit)
    let installer = HubInstaller(directory: directory) { _ in LocalFileSource(url) }
    _ = try await installer.install(pin)
    let roots = try await ModelStore.shared.roots(in: directory)
    let root = try XCTUnwrap(roots.first)
    let selection = try HubSelection(pin, maxBytes: HubInstaller.limit)
    let found = try await selection.findInstallation(in: directory)
    XCTAssertEqual(found, root)
    for other in [json.replacingOccurrences(of: digest, with: String(repeating: "0", count: 64)),
                  json.replacingOccurrences(of: String(repeating: "a", count: 40), with: String(repeating: "b", count: 40))] {
      let different = try HubSelection(descriptor: Data(other.utf8), maxBytes: HubInstaller.limit)
      let mismatch = try await different.findInstallation(in: directory)
      XCTAssertNil(mismatch)
    }
    let ids = try await HubSelection.withInstalled(in: root, maxBytes: HubInstaller.limit) { paths in
      let driver = "pkg.nxrt.text.generate@1"
      let disabled = try await Model.withInspected(paths[0], disabledDrivers: [driver]) { $0.workflowReport }
      XCTAssertTrue(disabled.generationChoices.isEmpty)
      XCTAssertTrue(disabled.summary.contains(driver))
      XCTAssertFalse(disabled.inputInterfaces.isEmpty)
      let report = try await Model.withInspected(paths[0], maxLoadBytes: Int(HubInstaller.limit)) { $0.workflowReport }
      XCTAssertEqual(report.generationChoices.map(\.name), ["reply"])
      let previous = try XCTUnwrap(report.generationChoices.first)
      try await Model.withInspected(paths[0], disabledDrivers: [driver]) { restricted in
        do {
          _ = try await restricted.prepareGeneration(previous)
          XCTFail("Reused a generation view excluded by current policy")
        } catch {
          XCTAssertTrue(String(describing: error).contains("Inspect the model again"))
        }
      }
      let model = try await Model.inspect(paths[0], maxLoadBytes: Int(HubInstaller.limit))
      do {
        XCTAssertEqual(report.generationChoices, model.generationChoices)
        let choice = try XCTUnwrap(report.generationChoices.first)
        let program = try await model.prepareGeneration(choice)
        try await ModelStore.shared.remove(root)
        let result = try await program.withGeneration(.text("user hello assistant"), maxNewTokens: 2, rendering: .ids) { events in
          var ids: [UInt32] = []
          for try await event in events { ids.append(event.token) }
          return ids
        }
        await model.close()
        return result
      } catch {
        await model.close()
        throw error
      }
    }
    XCTAssertEqual(ids, [4, 5])
    XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
  }

  func testFailedUpdatePreservesInstalledRevision() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let bytes = try Data(contentsOf: XCTUnwrap(Bundle.main.url(forResource: "external", withExtension: "nxrtpackage")))
    func pin(_ revision: String, _ name: String, _ data: Data) throws -> HubArtifact {
      let descriptor = try JSONSerialization.data(withJSONObject: [
        "repository": "test/model", "revision": String(repeating: revision, count: 40),
        "filename": name, "bytes": data.count,
        "sha256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
      ])
      return try HubArtifact(descriptor: descriptor, maxBytes: HubInstaller.limit)
    }
    let old = try pin("a", "model.nxrtpackage", bytes)
    let next = try pin("b", "model.nxrtpackage", bytes)
    let config = try pin("b", "config.json", Data("{}".utf8))
    func store(interrupt: Bool = false, corrupt: Bool = false) -> HubInstaller {
      HubInstaller(directory: directory) {
        RevisionSource(artifact: $0, model: next, payload: bytes, interrupt: interrupt, corrupt: corrupt)
      }
    }
    let root = try await store().install(old, companions: [], progress: nil)
    let files = ModelStore.shared
    func restore(_ url: URL) throws -> HubSelection {
      try HubSelection(descriptor: Data(contentsOf: url.appendingPathComponent("hub.json")), maxBytes: HubInstaller.limit)
    }
    func verifyOld() async throws {
      let roots = try await files.roots(in: directory)
      XCTAssertEqual(roots.map(\.lastPathComponent), [root.lastPathComponent])
      let budget = try await files.budget(directory)
      XCTAssertEqual(budget.charged, old.bytes)
      let saved = try restore(root)
      XCTAssertEqual(saved.files.map(\.descriptor), [old.descriptor])
      let model = try await Session.load(saved.open(in: root)[0])
      let outputs = try await model.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
      await model.close()
      XCTAssertEqual(try outputs["Y"]?.floats(), [5])
    }
    func update(_ source: HubInstaller) async throws {
      _ = try await source.install(next, companions: [config], progress: nil)
      XCTFail("Published a failed update")
    }
    try await files.setLimit(old.bytes, in: directory)
    do { try await update(store()) } catch let error as ModelStoreError {
      XCTAssertTrue(error.message.contains("quota"))
    }
    try await verifyOld()
    try await files.setLimit(old.bytes + next.bytes + config.bytes, in: directory)
    do { try await update(store(interrupt: true)) } catch let error as URLError {
      XCTAssertEqual(error.code, .networkConnectionLost)
    }
    try await verifyOld()
    do { try await update(store(corrupt: true)) } catch is HubError {}
    try await verifyOld()
    let retry = store()
    let pending = try await retry.list()
    let saved = try XCTUnwrap(pending.first?.files)
    XCTAssertEqual(saved.count, 2)
    let replacement = try await retry.install(saved[0], companions: [saved[1]], progress: nil)
    let roots = try await files.roots(in: directory)
    XCTAssertEqual(Set(roots.map(\.lastPathComponent)), [root.lastPathComponent, replacement.lastPathComponent])
    let restored = try restore(replacement)
    XCTAssertEqual(restored.files.first?.descriptor, next.descriptor)
    XCTAssertEqual(try restored.open(in: replacement).count, 2)
    // Neither missing nor same-size corrupted companions may reach inference.
    let companion = config.file(in: replacement)
    for payload in [Data("[]".utf8), nil] {
      if let payload { try payload.write(to: companion) }
      else { try FileManager.default.removeItem(at: companion) }
      do {
        try await HubSelection.withInstalled(in: replacement, maxBytes: HubInstaller.limit) { _ in
          XCTFail("Opened an incomplete selection")
        }
      } catch let error as HubError {
        XCTAssertTrue(error.message.contains("config.json"), error.message)
        XCTAssertTrue(error.message.contains("Reinstall"), error.message)
        XCTAssertFalse(error.message.contains(replacement.lastPathComponent))
      }
    }
    try await files.remove(replacement)
    try await verifyOld()
    let remaining = try await retry.list()
    XCTAssertTrue(remaining.isEmpty)
  }

  func testResumeOffline() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    func pin(_ filename: String, _ size: Int, _ hash: String) throws -> HubArtifact {
      let descriptor = """
        {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"\(filename)","bytes":\(size),"sha256":"\(hash)"}
        """
      return try HubArtifact(descriptor: Data(descriptor.utf8), maxBytes: HubInstaller.limit)
    }
    let model = try pin("model.onnx", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    let tokenizer = try pin("tokenizer.json", 2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a")
    XCTAssertThrowsError(try HubSelection(model, companions: [model], maxBytes: 10))
    XCTAssertThrowsError(try HubSelection(model, companions: [tokenizer], maxBytes: 4))
    for (old, new) in [("test/model", "test/other"), (String(repeating: "a", count: 40), String(repeating: "b", count: 40))] {
      let changed = String(decoding: tokenizer.descriptor, as: UTF8.self).replacingOccurrences(of: old, with: new)
      let other = try HubArtifact(descriptor: Data(changed.utf8), maxBytes: 10)
      XCTAssertThrowsError(try HubSelection(model, companions: [other], maxBytes: 10))
    }
    let paused = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await HubInstaller(directory: directory).install(model, companions: [tokenizer], progress: nil)
    }
    do {
      _ = try await paused.value
      XCTFail("Cancelled install was published")
    } catch is CancellationError {}
    let store = HubInstaller(directory: directory)
    let items = try await store.list()
    let item = try XCTUnwrap(items.first)
    XCTAssertEqual(item.files.map(\.url), [model.url, tokenizer.url])
    do {
      _ = try await store.install(model, companions: [], progress: nil)
      XCTFail("Replaced an unfinished plan")
    } catch is HubError {}
    try Data("abc".utf8).write(to: model.file(in: item.id))
    let cache = item.id.appendingPathComponent(".transfers")
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    let part = tokenizer.file(in: cache).appendingPathExtension("2.part")
    try Data("{}".utf8).write(to: part)
    try await ModelStore.shared.setLimit(4, in: directory)
    do {
      _ = try await store.install(item.files[0], companions: [item.files[1]], progress: nil)
      XCTFail("Quota did not include the tokenizer")
    } catch let error as ModelStoreError {
      XCTAssertTrue(error.message.contains("quota"))
    }
    XCTAssertEqual(try Data(contentsOf: part), Data("{}".utf8))
    try await ModelStore.shared.setLimit(5, in: directory)
    let stray = item.id.appendingPathComponent("unverified")
    try Data([1]).write(to: stray)
    do {
      _ = try await store.install(item.files[0], companions: [item.files[1]])
      XCTFail("Published an unverified file")
    } catch let error as HubError {
      XCTAssertTrue(error.message.contains("Unexpected staging files"))
    }
    try FileManager.default.removeItem(at: stray)
    let result = try await store.install(item.files[0], companions: [item.files[1]], progress: nil)
    let usage = try await ModelStore.shared.budget(directory)
    XCTAssertEqual(usage.charged, 5)
    XCTAssertFalse(FileManager.default.fileExists(atPath: result.appendingPathComponent(".transfers").path))
    XCTAssertEqual(try Data(contentsOf: model.open(in: result)), Data("abc".utf8))
    XCTAssertEqual(try Data(contentsOf: tokenizer.open(in: result)), Data("{}".utf8))
    let manifest = try Data(contentsOf: result.appendingPathComponent("hub.json"))
    let restored = try HubSelection(descriptor: manifest, maxBytes: 5)
    let graphOnly = try HubSelection(model, maxBytes: 5)
    let reversed = try HubSelection(tokenizer, companions: [model], maxBytes: 5)
    let otherGraph = try await graphOnly.findInstallation(in: directory)
    let otherOrder = try await reversed.findInstallation(in: directory)
    XCTAssertNil(otherGraph)
    XCTAssertNil(otherOrder)
    XCTAssertEqual(restored.identities, [model.identity, tokenizer.identity])
    XCTAssertEqual(try restored.open(in: result), [model.file(in: result), tokenizer.file(in: result)])
    XCTAssertThrowsError(try HubSelection(descriptor: manifest, maxBytes: 4))
    try Data("[]".utf8).write(to: tokenizer.file(in: result))
    XCTAssertThrowsError(try restored.open(in: result))
    try FileManager.default.removeItem(at: tokenizer.file(in: result))
    XCTAssertThrowsError(try restored.open(in: result))
    let remaining = try await store.list()
    XCTAssertTrue(remaining.isEmpty)
    try FileManager.default.createDirectory(at: item.id, withIntermediateDirectories: true)
    let broken = try await store.list()
    let unreadable = try XCTUnwrap(broken.first)
    XCTAssertTrue(unreadable.files.isEmpty)
    let record = item.id.appendingPathComponent("download.json")
    let replacement = try HubSelection(model, maxBytes: 5)
    try replacement.descriptor.write(to: record)
    for stale in [item, unreadable] {
      do {
        try await store.discard(stale)
        XCTFail("A stale action removed a different download.")
      } catch is HubError {}
      let current = try await store.list()
      XCTAssertEqual(current.first?.selection?.identities, replacement.identities)
    }
    try FileManager.default.removeItem(at: record)
    let nested = item.id.appendingPathComponent(".transfers")
    try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: false)
    try FileManager.default.createSymbolicLink(at: nested.appendingPathComponent("installed"), withDestinationURL: result)
    let refreshed = try await store.list()
    try await store.discard(XCTUnwrap(refreshed.first))
    XCTAssertFalse(FileManager.default.fileExists(atPath: item.id.path))
    _ = try model.open(in: result)
  }
}
#endif
