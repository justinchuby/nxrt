import Foundation
import NXRT
import NXRTText
import NXRTHub

// Nano encodes complete utterances. Recompute drafts at widening intervals
// to bound work, and always start a fresh decoder cache for a new encoding.
struct CaptionSegment {
  private var pcm: [Float] = []
  private var quiet = 0

  mutating func push(_ frame: [Float]) -> (audio: [Float], final: Bool, consumed: Int)? {
    let silent = frame.reduce(Float.zero) { $0 + $1 * $1 } < Float(frame.count) * 0.00000625
    if silent && pcm.isEmpty { return nil }
    pcm += frame
    quiet = silent ? quiet + frame.count : 0
    if quiet >= 12800 || pcm.count >= 240000 { return finish() }
    return [32000, 80000, 160000].contains(pcm.count) && !silent ? (pcm, false, pcm.count) : nil
  }

  mutating func finish() -> (audio: [Float], final: Bool, consumed: Int)? {
    defer { pcm = []; quiet = 0 }
    return pcm.count < 4800 ? nil : (Array(pcm.dropLast(max(0, quiet - 2400))), true, pcm.count)
  }
}

struct Cohere {
  let front, encoder, decoder: Session
  let tokenizer, alignment: Tokenizer
  let names: [String]

  private func recognize(_ audio: [Float], start: Int?) async throws -> (String, [String]) {
    let input = Tensor(audio, shape: [1, Int64(audio.count)])
    let features = try await front.run(["pcm": input], outputs: ["input_features"])
    let outputs = ["last_hidden_state"] + (start == nil ? [] : ["word_timestamp_logits", "word_boundary_logits"])
    let hidden = try await encoder.run(features, outputs: outputs)
    var feeds: [String: Tensor] = [:]
    feeds["encoder_hidden_states"] = hidden["last_hidden_state"]
    let cache = names.filter { $0.hasPrefix("present.") }.map {
      ($0, $0.replacingOccurrences(of: "present.", with: "past_key_values."))
    }
    for (_, key) in cache {
      feeds[key] = Tensor([], shape: [1, key.contains(".encoder.") ? 8 : 4, 0, 128])
    }
    // Auto language, verbatim transcription prompt from processor_config.json.
    var ids: [Int64] = [13764, 7, 4, 5, 221, 21]
    var generated: [Int64] = []
    for _ in 0..<192 {
      try Task.checkCancellation()
      feeds["input_ids"] = try Tensor(int64: ids, shape: [1, Int64(ids.count)])
      let out = try await decoder.run(feeds, outputs: names)
      guard let scores = try out["logits"]?.floats().suffix(16384), scores.count == 16384,
            let index = scores.indices.max(by: { scores[$0] < scores[$1] }) else {
        throw LabError("Unexpected Nano vocabulary. Reinstall the model.")
      }
      let id = Int64(index - scores.startIndex)
      if id == 1 { return ("", []) }
      if id == 3 {
        let phrase = try tokenizer.decode(generated, skipSpecialTokens: true).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let start, !phrase.isEmpty, let ctc = hidden["word_timestamp_logits"],
              let edges = hidden["word_boundary_logits"] else { return (phrase, []) }
        return (phrase, try NanoAlignment.timeline(phrase, tokenizer: tokenizer, alignment: alignment,
                                                    ctc: ctc.floats(), boundaries: edges.floats(),
                                                    start: start, length: audio.count/160))
      }
      generated.append(id)
      ids = [id]
      for (name, key) in cache { feeds[key] = out[name] }
    }
    throw LabError("Nano reached its token limit. Try shorter phrases.")
  }

  static func run(_ selection: HubSelection, root: URL, admission: HostAdmission, sample: Bool,
                  timeline: @MainActor @Sendable (String) -> Void,
                  ready: SpeechStream.Ready, update: @MainActor @Sendable (String, String) -> Void) async throws {
    let files = try selection.open(in: root)
    var audio: [Float] = []
    if sample {
      let pins = try HubSelection(descriptor: Data(contentsOf: Speech.resource("starling.json")), maxBytes: Downloads.ceiling)
      let folder = URL.cachesDirectory.appendingPathComponent("nxrt-caption-samples")
      for pin in pins.files.dropFirst(4) {
        let file: URL
        if let cached = try? pin.open(in: folder) { file = cached }
        else { file = try await pin.download(to: folder) }
        audio += try Speech.waveform(file, maxFrames: 240000).floats() + [Float](repeating: 0, count: 32000)
      }
    }
    // Restore relative ONNX external-data paths without copying the weights.
    let dir = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let models = ["encoder_model_q4.onnx", "decoder_model_merged_q4.onnx"].map { dir.appendingPathComponent($0) }
    for (i, url) in models.enumerated() {
      try FileManager.default.linkItem(at: files[2*i], to: url)
      try FileManager.default.linkItem(at: files[2*i+1], to: dir.appendingPathComponent(url.lastPathComponent + "_data"))
    }
    var sessions: [Session] = []
    do {
      for url in [try Speech.resource("cohere_features.onnx.textproto")] + models {
        try Task.checkCancellation()
        sessions.append(try await Session.load(url, maxLoadBytes: 600_000_000, admission: admission))
      }
      let names = try await sessions[2].signature().outputs.map(\.name)
      let model = try Cohere(front: sessions[0], encoder: sessions[1], decoder: sessions[2],
                             tokenizer: Tokenizer(json: Data(contentsOf: files[4])),
                             alignment: Tokenizer(json: Data(contentsOf: files[5])), names: names)
      try await SpeechStream.input(sample ? audio : nil, ready: ready, capacity: sample ? 160 : 192) { blocks, rate in
        let converter = rate == 16000 ? nil : try CaptionResampler(rate: rate)
        var segment = CaptionSegment()
        var pending: [Float] = []
        var committed = ""
        var stamps: [String] = []
        var compute = Duration.zero
        var samples = 0
        func emit(_ event: (audio: [Float], final: Bool, consumed: Int)?) async throws {
          guard let event else { return }
          try Task.checkCancellation()
          let start = ContinuousClock.now
          let (phrase, lines) = try await model.recognize(event.audio, start: event.final ? samples - event.consumed : nil)
          if !lines.isEmpty {
            stamps = Array((stamps + lines).suffix(128))
            await timeline(stamps.joined(separator: "\n"))
          }
          compute += start.duration(to: .now)
          let value = String([committed, phrase].filter { !$0.isEmpty }.joined(separator: "\n").suffix(1600))
          if event.final { committed = value }
          let ratio = String(format: "%.3f", compute / Duration.seconds(Double(samples) / 16000))
          await update(value, (event.final ? "Final" : "Draft") + " · Compute RTF " + ratio)
        }
        func ingest(_ block: [Float]) async throws {
          pending += block
          while pending.count >= 1600 {
            samples += 1600
            let frame = Array(pending.prefix(1600))
            pending.removeFirst(1600)
            try await emit(segment.push(frame))
          }
        }
        for try await block in blocks {
          try Task.checkCancellation()
          try await ingest(converter?.convert(block) ?? block)
        }
        if let converter { try await ingest(converter.convert([])) }
        if !pending.isEmpty {
          samples += pending.count
          try await emit(segment.push(pending))
        }
        try await emit(segment.finish())
      }
    } catch {
      for session in sessions { await session.close() }
      throw error
    }
    for session in sessions { await session.close() }
  }
}

// Frame positions are in 10 ms mel hops. The CTC head advances eight hops
// at a time. Repeated labels must have a blank between them.
enum NanoAlignment {
  static func spans(_ labels: [Int], scores: [Float], blank: Int = 14964) -> [Range<Int>]? {
    let width = blank + 1
    let frames = scores.count / width
    let required = labels.count + zip(labels, labels.dropFirst()).filter(==).count
    let split = required > frames ? 2 : 1
    guard !labels.isEmpty, labels.allSatisfy({ (0..<blank).contains($0) }),
          scores.count % width == 0, required <= frames * split else { return nil }
    let n = labels.count * 2 + 1
    var prior = [Float](repeating: -.infinity, count: n)
    prior[0] = 0
    var back = [UInt8](repeating: 0, count: frames * split * n)
    for t in 0..<frames * split {
      var row = prior
      for s in 0..<n {
        let id = s % 2 == 0 ? blank : labels[s/2]
        var p = s
        if s > 0 && prior[s-1] > prior[p] { p = s-1 }
        if s >= 3 && s % 2 == 1 && id != labels[s/2-1] && prior[s-2] > prior[p] { p = s-2 }
        row[s] = prior[p] + scores[t/split * width + id]
        back[t*n+s] = UInt8(s-p)
      }
      prior = row
    }
    var state = prior[n-1] > prior[n-2] ? n-1 : n-2
    guard prior[state].isFinite else { return nil }
    var result = [Range<Int>](repeating: 0..<0, count: labels.count)
    let step = 8 / split
    for t in (0..<frames * split).reversed() {
      if state % 2 == 1 {
        let i = state/2
        result[i] = t*step..<max((t+1)*step, result[i].upperBound)
      }
      state -= Int(back[t*n+state])
    }
    return result
  }

  // Choose ordered starts/ends jointly, using the pinned processor's
  // ±480 ms search radius, 60 ms minimum duration and distance penalty.
  static func refine(_ anchors: [Int], _ logits: [Float], length: Int) -> [Int]? {
    guard length > 0, logits.count >= 2*length else { return nil }
    var prev = [Double](repeating: 0, count: length+1)
    var links: [[Int]] = []
    for (i, anchor) in anchors.enumerated() {
      let side = i % 2
      var row = [Double](repeating: -.infinity, count: length+1)
      var back = [Int](repeating: 0, count: length+1)
      var best = 0
      for j in 0...length {
        let k = j - side*6
        if k < 0 { continue }
        if prev[k] >= prev[best] { best = k }
        guard abs(j-anchor) <= 48 else { continue }
        let x = Double(logits[2*min(j, length-1)+side])
        row[j] = prev[best] + min(0, x) - log1p(exp(-abs(x))) - 0.05*Double(abs(j-anchor))
        back[j] = best
      }
      links.append(back)
      prev = row
    }
    guard var p = prev.indices.max(by: { prev[$0] < prev[$1] }), prev[p].isFinite else { return nil }
    var times = anchors
    for i in times.indices.reversed() { times[i] = p; p = links[i][p] }
    return times
  }

  static func timeline(_ text: String, tokenizer: Tokenizer, alignment: Tokenizer,
                       ctc: [Float], boundaries: [Float], start: Int, length: Int) throws -> [String] {
    let letters = text.unicodeScalars.filter { CharacterSet.letters.contains($0) }
    let cjk = letters.filter { (0x3040...0x30ff).contains($0.value) || (0x3400...0x9fff).contains($0.value) ||
      (0x20000...0x323af).contains($0.value) }
    var words: [String] = []
    if cjk.count*2 > letters.count {
      var bytes: [Int64] = []
      for id in try tokenizer.encode(text) {
        bytes.append(id)
        let piece = try tokenizer.decode(bytes)
        if piece.contains("\u{fffd}") { continue }
        words.append(piece)
        bytes.removeAll()
      }
    } else { words = text.split(whereSeparator: \.isWhitespace).map(String.init) }
    var labels: [Int] = []
    var units: [(String, Range<Int>)] = []
    for word in words where !word.isEmpty {
      let base = labels.count
      labels += try alignment.encode(word).filter { $0 != 14964 }.map(Int.init)
      if labels.count > base { units.append((word, base..<labels.count)) }
    }
    guard let spans = spans(labels, scores: ctc) else { return ["Timing unavailable"] }
    let anchors = units.flatMap { _, range in
      [spans[range.lowerBound].lowerBound, spans[range.upperBound-1].upperBound]
    }
    let times = refine(anchors, boundaries, length: length) ?? anchors
    func stamp(_ t: Int) -> String {
      let cs = start/160 + min(t, length)
      return String(format: "%02d:%02d.%02d", cs/6000, cs/100%60, cs%100)
    }
    return units.indices.map { "\(stamp(times[2*$0]))–\(stamp(times[2*$0+1]))  \(units[$0].0)" }
  }
}
