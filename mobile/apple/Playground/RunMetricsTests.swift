#if DEBUG
@testable import Playground
import AVFoundation
import NXRT
import NXRTWorkflow
import XCTest

final class RunMetricsTests: XCTestCase {
  func testGroundedPhotoChat() async throws {
    let file = URL.cachesDirectory.appendingPathComponent("grounded.nxrtpackage")
    try XCTSkipUnless(FileManager.default.fileExists(atPath: file.path), "Stage the local photo chat package")
    try await Model.withInspected(file, maxLoadBytes: 600_000_000) { owner in
      let choice = try XCTUnwrap(owner.generationChoices.first { $0.rgb != nil })
      let program = try await owner.prepareGeneration(choice)
      func check(_ rgb: Tensor, expected: String, prompts: [String]) async throws {
        let options = ChatOptions(maxRenderedBytes: 8192, maxOperations: 16384,
                                  image: .init(messageIndex: 0, rgb: rgb))
        var history: [ChatMessage] = []
        for prompt in prompts {
          history.append(.init(.user, prompt))
          let answer = try await program.withGeneration(.chat(history, options: options), maxNewTokens: 6) { events in
            var text = ""
            for try await event in events {
              if let snapshot = event.text { text = snapshot }
            }
            return text
          }
          XCTAssertEqual(answer.lowercased().split { !$0.isLetter }.map(String.init), [expected])
          history.append(.init(.assistant, answer))
        }
      }
      for (color, channel) in [("red", 0), ("blue", 2)] {
        let pixels = Data((0..<(32 * 32 * 3)).map { $0 % 3 == channel ? UInt8.max : 0 })
        let rgb = Tensor(dataType: 2, shape: [1,32,32,3], bytes: pixels)
        try await check(rgb, expected: color, prompts: [
          "What color is the image? Answer in one word.", "What was the color again? One word."
        ])
      }
      let sample = try await Photo.source(nil)
      try await check(sample.rgb, expected: "cat", prompts: ["What animal is shown? Answer in one word."])
    }
  }

  func testPhotoChat() async throws {
    let file = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "photoChat", withExtension: "nxrtpackage"))
    try await Model.withInspected(file, maxLoadBytes: 1000000) { owner in
      let choice = try XCTUnwrap(owner.generationChoices.first)
      XCTAssertEqual(choice.rgb, "photo")
      let program = try await owner.prepareGeneration(choice)
      let question = ChatMessage(.user, "color")
      func ask(_ rgb: Tensor?, _ history: [ChatMessage]) async throws -> (String?, Int?) {
        let options = ChatOptions(maxRenderedBytes: 1024, maxOperations: 10000,
                                  image: rgb.map { .init(messageIndex: 0, rgb: $0) })
        return try await program.withGeneration(.chat(history, options: options), maxNewTokens: 4) { events in
          var rows: Int?
          var answer: String?
          var stopped = false
          for try await event in events {
            if rows == nil { rows = event.consumed }
            if let text = event.text { answer = text }
            stopped = event.stopped
          }
          XCTAssertTrue(stopped)
          return (answer, rows)
        }
      }
      for (bytes, label) in [([UInt8(255),0,0],"red"), ([0,255,0],"green")] as [([UInt8], String)] {
        let rgb = Tensor(dataType: 2, shape: [1,1,1,3], bytes: Data(bytes))
        let first = try await ask(rgb, [question])
        XCTAssertEqual(first.0, label)
        XCTAssertEqual(first.1, 3)
        let next = try await ask(rgb, [question, .init(.assistant,label), .init(.user,"again")])
        XCTAssertEqual(next.0, label)
        XCTAssertEqual(next.1, 5)
      }
      do {
        _ = try await ask(nil, [question])
        XCTFail("A new turn must not inherit a previous attachment")
      } catch { XCTAssertTrue(error.localizedDescription.contains("RGB"), error.localizedDescription) }
    }
  }

  func testNanoSegments() throws {
    let policy = try Speech.resource("workflows").appendingPathComponent("nanoFeatures/paired.json")
    let segment = try Utterances(policy: Data(contentsOf: policy), sampleRate: 16000, maxSamples: 240000)
    let silence = [Float](repeating: 0, count: 1600)
    let speech = [Float](repeating: 0.2, count: 1600)
    for _ in 0..<25 { XCTAssertNil(try segment.push(silence)) }
    for _ in 0..<19 { XCTAssertNil(try segment.push(speech)) }
    XCTAssertEqual(try segment.push(speech)?.final, false)
    for _ in 0..<7 { XCTAssertNil(try segment.push(silence)) }
    let first = try XCTUnwrap(segment.push(silence))
    XCTAssertTrue(first.final)
    XCTAssertEqual(first.start, 40000)
    XCTAssertEqual(first.endExclusive, 84800)
    XCTAssertEqual(first.audio.count, 34400)
    let events = try (0..<150).compactMap { _ in try segment.push(speech) }
    XCTAssertEqual(events.map { $0.audio.count }, [32000, 80000, 160000, 240000])
    XCTAssertEqual(events.map { $0.final }, [false, false, false, true])
    for _ in 0..<3 { XCTAssertNil(try segment.push(speech)) }
    XCTAssertEqual(try segment.finish()?.audio.count, 4800)
    XCTAssertNil(try segment.finish())
  }

  func testHostConditionsCoverBothSessions() {
    let base = HostConditions(callLimit: 2, lowPower: false, thermal: "nominal")
    let reduced = HostConditions(callLimit: 1, lowPower: true, thermal: "critical")
    let hot = HostConditions(callLimit: 2, lowPower: false, thermal: "serious")
    let power = HostConditions(callLimit: 2, lowPower: true, thermal: "nominal")
    let missing = HostConditions(callLimit: 2, lowPower: false, thermal: "unavailable")
    XCTAssertEqual(base.assessment(against: [base, base, base]), "matched")
    XCTAssertEqual(base.assessment(against: [base, reduced, base]), "grantChanged")
    XCTAssertEqual(base.assessment(against: [base, base, hot]), "thermalChanged")
    XCTAssertEqual(base.assessment(against: [power]), "powerChanged")
    XCTAssertEqual(missing.assessment(against: [missing]), "incomplete")
    XCTAssertEqual(base.assessment(against: [base, base, missing]), "incomplete")
  }

  // Exercise the native CPU audio path without downloading a voice. Some
  // simulator BNNS versions report success but leave wide images untouched.
  func testWideAudioConvolution() async throws {
    let graph = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".onnx.textproto")
    let model = """
      ir_version: 9
      opset_import { version: 18 }
      graph {
        name: "wide_audio"
        input { name: "x" type { tensor_type { elem_type: 1 shape {
          dim { dim_value: 1 } dim { dim_value: 32 } dim { dim_param: "samples" }
        } } } }
        input { name: "w" type { tensor_type { elem_type: 1 shape {
          dim { dim_value: 1 } dim { dim_value: 32 } dim { dim_value: 7 }
        } } } }
        initializer { name: "b" data_type: 1 dims: 1 float_data: 4 }
        node { op_type: "Conv" input: "x" input: "w" input: "b" output: "y"
          attribute { name: "pads" type: INTS ints: 3 ints: 3 } }
        output { name: "y" type { tensor_type { elem_type: 1 shape {
          dim { dim_value: 1 } dim { dim_value: 1 } dim { dim_param: "samples" }
        } } } }
      }
      """
    try model.write(to: graph, atomically: true, encoding: .utf8)
    defer { try? FileManager.default.removeItem(at: graph) }
    let session = try await Session.load(graph)
    var weights = [Float](repeating: 0, count: 32 * 7)
    weights[3] = 1
    weights[31 * 7 + 3] = 2
    let w = Tensor(weights, shape: [1, 32, 7])
    do {
      for count in [1024, 46336, 48640] {
        let x = Tensor([Float](repeating: 1, count: 32 * count), shape: [1, 32, Int64(count)])
        let result = try await session.run(["x": x, "w": w], outputs: ["y"])
        let samples = try XCTUnwrap(result["y"]).floats()
        XCTAssertEqual(samples.count, count)
        XCTAssertTrue(samples.allSatisfy { $0 == 7 }, "Incorrect convolution at length \(count)")
      }
    } catch {
      await session.close()
      throw error
    }
    await session.close()
  }

  func testSpeechSynthesis() throws {
    let clip = try SpeechClip(Tensor([-1.2, 0.5, 1.2], shape: [1, 3]), rate: 16000)
    XCTAssertEqual(clip.samples, [-32767, 16383, 32767])
    XCTAssertEqual(Array(clip.wav.suffix(6)), [1, 128, 255, 63, 255, 127])
    let second = try SpeechClip(Tensor(Array(repeating: 0.1, count: 22050), shape: [1, 22050]), rate: 22050)
    let player = try AVAudioPlayer(data: second.wav)
    XCTAssertEqual(player.numberOfChannels, 1)
    XCTAssertEqual(player.format.sampleRate, 22050)
    XCTAssertEqual(player.duration, 1.0, accuracy: 0.00001)
    for values: [Float] in [[0], [.nan], [.infinity]] {
      XCTAssertThrowsError(try SpeechClip(Tensor(values, shape: [1, 1]), rate: 16000))
    }
    XCTAssertThrowsError(try SpeechClip(Tensor([1], shape: [1]), rate: 16000))
  }

  @MainActor
  func testSpeechPlayback() async throws {
    let clip = try SpeechClip(Tensor(Array(repeating: 0.01, count: 16000), shape: [1, 16000]), rate: 16000)
    let playback = Task { try await clip.play(volume: 0) }
    try await Task.sleep(for: .milliseconds(150))
    playback.cancel()
    do {
      try await playback.value
      XCTFail("Playback should stop on cancellation")
    } catch is CancellationError {}
    try await clip.play(volume: 0)
  }

  func testCancelMicrophoneMonitor() async throws {
    let (blocks, writer) = SpeechStream.Blocks.makeStream()
    let watchdog = MicrophoneWatchdog()
    let task = Task { try await watchdog.monitor(writer) }
    task.cancel()
    do {
      try await task.value
      XCTFail("The monitor must stop with capture")
    } catch is CancellationError {}
    writer.finish()
    var iterator = blocks.makeAsyncIterator()
    let end = try await iterator.next()
    XCTAssertNil(end)
  }

  func testCaptionTiming() {
    var timing = CaptionTiming(hop: .milliseconds(320))
    XCTAssertNil(timing.factor)
    XCTAssertTrue(timing.summary.isEmpty)
    timing.record(.milliseconds(160))
    XCTAssertEqual(timing.factor, 0.5)
    timing.record(.milliseconds(320))
    timing.record(.milliseconds(480))
    XCTAssertEqual(timing.factor, 1)
    XCTAssertEqual(timing.longest, .milliseconds(480))
    XCTAssertEqual(timing.slow, 1)
    XCTAssertEqual(timing.steps, 3)
  }

  func testMissingAudioCallbacks() async throws {
    let (blocks, writer) = SpeechStream.Blocks.makeStream()
    let watchdog = MicrophoneWatchdog()
    watchdog.received()
    writer.yield([0])
    try await watchdog.monitor(writer, timeout: .milliseconds(10))
    var iterator = blocks.makeAsyncIterator()
    let silence = try await iterator.next()
    XCTAssertEqual(silence, [0])
    do {
      _ = try await iterator.next()
      XCTFail("Missing callbacks should fail the stream")
    } catch let error as LabError {
      XCTAssertTrue(error.localizedDescription.contains("timed out"))
    }
  }

  func testContinuousMicrophoneResampling() async throws {
    func convert(_ samples: [Float], block: Int, from: Int, to: Int) async throws -> [Float] {
      let source = SpeechStream.Blocks { continuation in
        continuation.yield([])
        for offset in stride(from: 0, to: samples.count, by: block) {
          continuation.yield(Array(samples[offset..<min(offset + block, samples.count)]))
        }
        continuation.finish()
      }
      var pcm = [Float]()
      for try await chunk in try ResampledPCM(source, from: UInt32(from), to: UInt32(to)) {
        XCTAssertFalse(chunk.isEmpty)
        pcm += chunk
      }
      return pcm
    }
    for (rate, target) in [(8000, 16000), (44100, 16000), (48000, 24000), (16000, 16000), (16000, 8000)] {
      let signal = (0..<rate).map { Float($0 % 301) / 301 }
      let single = try await convert(signal, block: rate, from: rate, to: target)
      let split = try await convert(signal, block: 997, from: rate, to: target)
      XCTAssertEqual(split.count, target)
      XCTAssertTrue(single == split)
      if rate == target { XCTAssertTrue(split == signal) }
    }
    let failed = SpeechStream.Blocks { source in
      source.yield([1])
      source.finish(throwing: CancellationError())
    }
    do {
      for try await _ in try ResampledPCM(failed, from: 16000, to: 24000) { XCTFail("Unexpected tail") }
      XCTFail("Lost cancellation")
    } catch is CancellationError {}
  }

  func testPacedFileWaitsForReader() async throws {
    let pcm = (0..<4803).map { Float($0) / 4803 }
    try await SpeechStream.input(pcm, ready: { _ in }, capacity: 1) { blocks, rate in
      XCTAssertEqual(rate, 16000)
      try await Task.sleep(for: .milliseconds(450))
      var received: [Float] = []
      for try await block in blocks { received += block }
      XCTAssertEqual(received, pcm)
    }
    try await SpeechStream.input(pcm, ready: { finish in finish() }) { blocks, _ in
      for try await _ in blocks { XCTFail("Audio delivered after finish") }
    }
  }

  @MainActor
  func testPackageSampleRate() async throws {
    let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    defer { try? FileManager.default.removeItem(at: root) }
    for ext in ["json", "txt", "onnx.textproto"] {
      let src = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "clipRate", withExtension: ext))
      try FileManager.default.copyItem(at: src, to: root.appendingPathComponent(
        ext == "json" ? "inference_metadata.json" : src.lastPathComponent))
    }
    let host = try ConcurrencyLimiter(limit: 1)
    let source = try await Model.withInspected(root, maxLoadBytes: 1000000, admission: host) { model in
      let descriptor = try XCTUnwrap(model.descriptors.first { $0.ctc != nil })
      let ctc = try XCTUnwrap(descriptor.ctc)
      return CTCSource.package({ root }, descriptor.entry, 1000000, Int(ctc.maxSamples), rate: Int(ctc.sampleRate))
    }
    let result = try await Speech.transcribe(Speech.resource("brother.wav"), source: source, admission: host)
    XCTAssertEqual(result.text, "complete")
    XCTAssertEqual(result.timing?.audioSeconds, 2.04)
    var final = ""
    try await SpeechStream.run(sample: true, source: source, admission: host, ready: { _ in }) { text, count, done in
      if done {
        XCTAssertEqual(count, 48960)
        final = text
      }
    }
    XCTAssertEqual(final, "complete")
  }

  func testCTCClipLimit() async throws {
    let clip = CTCSource.package({ throw LabError("Unexpected open") }, "listen", 1000, 17137, rate: 16000)
    XCTAssertNoThrow(try clip.check(17137))
    XCTAssertThrowsError(try clip.check(17138))
    for rate in [16000, 44100, 48000] {
      let (blocks, source) = SpeechStream.Blocks.makeStream()
      let (windows, output) = SpeechStream.Windows.makeStream()
      for _ in 0..<2 { source.yield(Array(repeating: 0, count: rate)) }
      source.finish()
      try await SpeechStream.collect(blocks, rate: rate, maxSamples: 17_137, into: output)
      var frames: Int64?
      for try await window in windows {
        if window.final { frames = try window.waveform().shape[1] }
      }
      XCTAssertTrue((17136...17137).contains(try XCTUnwrap(frames)))
    }
  }

  func testSpeechWindows() async throws {
    let (blocks, source) = SpeechStream.Blocks.makeStream()
    let (windows, output) = SpeechStream.Windows.makeStream()
    for offset in stride(from: 0, to: 32640, by: 317) {
      source.yield((offset..<min(offset + 317, 32640)).map { Float($0) })
    }
    source.finish()
    try await SpeechStream.collect(blocks, rate: 16000, into: output)
    var sizes = [Int]()
    for try await window in windows {
      sizes.append(window.samples.count)
      XCTAssertEqual(window.final, window.samples.count == 32640)
      XCTAssertTrue(window.samples.indices.allSatisfy { window.samples[$0] == Float($0) })
    }
    XCTAssertEqual(sizes.count, 3)
    XCTAssertEqual(sizes.last, 32640)
    XCTAssertThrowsError(try SpeechWindow(samples: [0], rate: 16000, final: true).waveform())
  }

  func testSpeechResampling() async throws {
    for rate in [8000, 16000, 44100, 48000] {
      let samples = (0..<rate).map { Float(sin(2 * Double.pi * 440 * Double($0) / Double(rate))) }
      let (blocks, source) = SpeechStream.Blocks.makeStream()
      let (windows, writer) = SpeechStream.Windows.makeStream()
      source.yield(samples)
      source.finish()
      try await SpeechStream.collect(blocks, rate: rate, target: 24000, maxSamples: 24000, into: writer)
      var iterator = windows.makeAsyncIterator()
      let final = try await iterator.next()
      let output = try XCTUnwrap(final).waveform().floats()
      XCTAssertEqual(output.count, 24000)
      let crossings = zip(output, output.dropFirst()).filter { $0 <= 0 && $1 > 0 }.count
      XCTAssertEqual(Double(crossings), 440, accuracy: 2)
    }
  }

  func testSpeechSlowConsumerKeepsFinalWindow() async throws {
    let (blocks, source) = SpeechStream.Blocks.makeStream()
    let (windows, output) = SpeechStream.Windows.makeStream(bufferingPolicy: .bufferingNewest(1))
    for i in 1...12 { source.yield(Array(repeating: Float(i), count: 16000)) }
    source.finish()
    try await SpeechStream.collect(blocks, rate: 16000, into: output)
    var count = 0
    for try await window in windows {
      count += 1
      XCTAssertTrue(window.final)
      XCTAssertEqual(window.samples.count, 160000)
      XCTAssertEqual(window.samples.first, 1)
      XCTAssertEqual(window.samples.last, 10)
    }
    XCTAssertEqual(count, 1)
  }

  func testUnavailablePlanIsDistinctFromZero() {
    let sample = ProcessMemory(residentBytes: nil, lifetimePeakResidentBytes: nil)
    let memory = RunMemory(beforeLoad: sample, afterLoad: sample, afterRuns: [sample])
    XCTAssertTrue(memory.activationSummary(nil).contains("Activation estimate · unavailable"))
    XCTAssertTrue(memory.activationSummary(0).contains("Activation estimate · 0 bytes"))
  }

  func testWarmSeriesExcludesFirstAndUsesNearestRank() throws {
    let short = WarmLatency(samples: [.max, 4, 2, 3, 1])
    XCTAssertEqual(short.count, 4)
    XCTAssertEqual(short.medianNanoseconds, 2.5)
    XCTAssertEqual(short.populationStdDevNanoseconds, 1.25.squareRoot(), accuracy: 1e-12)
    XCTAssertNil(short.p95Nanoseconds)
    let long = WarmLatency(samples: [.max] + Array(Int64(1)...50).reversed())
    XCTAssertEqual(long.medianNanoseconds, 25.5)
    XCTAssertEqual(long.p95Nanoseconds, 48)
    let data = try JSONEncoder().encode(short)
    XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("p95Nanoseconds"))
  }

  func testEmptyTokenAndFirstTextHaveDistinctTimestamps() throws {
    var timing = StreamTiming()
    XCTAssertNil(timing.rate)
    timing.record(at: 1, hasText: false)
    XCTAssertNil(timing.firstText)
    timing.record(at: 1, hasText: true)
    XCTAssertNil(timing.rate)
    timing.record(at: 1.5, hasText: false)
    XCTAssertEqual(timing.rate, 4)
    XCTAssertFalse(timing.summary.contains("p95"))
    var stream = StreamTiming()
    for index in 1...21 { stream.record(at: Double(index), hasText: index > 1) }
    XCTAssertEqual(stream.firstText, 2)
    XCTAssertEqual(stream.rate, 1)
    XCTAssertTrue(stream.summary.contains("p95"))
  }

  func testSpeechFactorIncludesAllStages() {
    let timing = SpeechTiming(frames: 32_640, input: .milliseconds(20), preparation: .milliseconds(190),
                              recognition: .milliseconds(800), cleanup: .milliseconds(10))
    XCTAssertEqual(timing.audioSeconds, 2.04, accuracy: 1e-12)
    XCTAssertEqual(timing.elapsed, .milliseconds(1020))
    XCTAssertEqual(timing.realTimeFactor, 0.5, accuracy: 1e-12)
  }

  func testWorkflowMemoryCheckpoints() {
    let before = ProcessMemory(residentBytes: 100, lifetimePeakResidentBytes: 900)
    let prepared = ProcessMemory(residentBytes: nil, lifetimePeakResidentBytes: nil)
    let returned = ProcessMemory(residentBytes: 300, lifetimePeakResidentBytes: 900)
    let closed = ProcessMemory(residentBytes: 120, lifetimePeakResidentBytes: 900)
    let report = RunMemory(beforeLoad: before, afterLoad: prepared, afterRuns: [returned])
    let text = report.workflowSummary(afterClose: closed)
    XCTAssertTrue(text.contains("before 100 B · prepared unavailable · returned 300 B · closed 120 B"))
    XCTAssertTrue(text.contains("Physical footprint · before unavailable"))
    XCTAssertTrue(text.contains("Process lifetime peak RSS · 900 B → 900 B"))
  }

  func testMissingCountersAndEarlierPeak() throws {
    let missing = ProcessMemory(residentBytes: nil, lifetimePeakResidentBytes: nil)
    let sample = ProcessMemory(residentBytes: 1024, lifetimePeakResidentBytes: 8192)
    let report = RunMemory(beforeLoad: sample, afterLoad: missing,
                           afterRuns: [sample, missing, sample, missing, sample])
    XCTAssertTrue(report.summary.contains("Largest post-run RSS · 1024 B"))
    XCTAssertTrue(report.summary.contains("8192 B → 8192 B"))
    XCTAssertTrue(report.summary.contains("loaded unavailable"))
    let data = try JSONEncoder().encode(report)
    let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    let runs = try XCTUnwrap(object["afterRuns"] as? [[String: Int]])
    XCTAssertEqual(runs.count, 5)
    XCTAssertEqual(runs[1], [:])
    XCTAssertEqual(runs[0], ["residentBytes": 1024, "lifetimePeakResidentBytes": 8192])
  }
}
#endif
