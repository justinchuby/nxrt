import PlaygroundKit
import AVFoundation
import NXRT
import NXRTHub
import SwiftUI

private let sampleText = "Welcome to the playground."

struct Synthesis: Sendable {
  let model: HubArtifact
  let vocab: HubArtifact

  static let pins: Synthesis? = {
    func pin(_ name: String) throws -> HubArtifact {
      guard let url = Bundle.main.url(forResource: name, withExtension: "json") else {
        throw LabError("Missing MMS voice descriptor. Reinstall Playground.")
      }
      return try HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 120_000_000)
    }
    return try? Synthesis(model: pin("mms"), vocab: pin("mms_vocab"))
  }()

  static func ids(_ text: String, table: [String: Int64]) throws -> [Int64] {
    guard text.utf8.count <= 100,
          text.contains(where: { $0.isASCII && $0.isLetter }),
          text.allSatisfy({ $0.isASCII && ($0.isLetter || " '-.,?!\n".contains($0)) }) else {
      throw LabError("Enter up to 100 English characters. Spell out numbers and use basic punctuation.")
    }
    let phrase = text.lowercased().split { " .,?!\n".contains($0) }.joined(separator: " ")
    // The pinned VITS export interleaves blank ID zero, including both ends.
    var ids: [Int64] = [0]
    for c in phrase {
      guard let id = table[String(c)] else { throw LabError("Missing character in MMS vocabulary. Reinstall the voice.") }
      ids.append(id)
      ids.append(0)
    }
    return ids
  }

  func render(root: URL, admission: HostAdmission, text: String) async throws -> SpeechClip {
    let table = try JSONDecoder().decode([String: Int64].self, from: Data(contentsOf: vocab.open(in: root)))
    let ids = try Self.ids(text, table: table)
    let shape: [Int64] = [1, Int64(ids.count)]
    let inputs = try [
      "input_ids": Tensor(int64: ids, shape: shape),
      "attention_mask": Tensor(int64: Array(repeating: 1, count: ids.count), shape: shape),
    ]
    try Task.checkCancellation()
    let session = try await Stage.load("mms", model.open(in: root), maxLoadBytes: 128_000_000, admission: admission, execution: .privateNodes)
    let outputs: [String: Tensor]
    do {
      outputs = try await session.run(inputs, outputs: ["waveform"])
    } catch {
      await session.close()
      throw error
    }
    await session.close()
    try Task.checkCancellation()
    guard let output = outputs["waveform"] else { throw LabError("Missing waveform. Reinstall the MMS voice.") }
    return try SpeechClip(output)
  }
}

struct SpeechClip: Sendable {
  let samples: [Int16]

  init(_ output: Tensor) throws {
    guard let values = try? output.floats(),
          output.shape == [1, Int64(values.count)], (1...480_000).contains(values.count),
          values.allSatisfy(\.isFinite), values.contains(where: { abs($0) > 0.001 }) else {
      throw LabError("Expected up to 30 seconds of audible mono speech. Try a shorter English sentence.")
    }
    samples = values.map { Int16(max(-1, min(1, $0)) * 32767) }
  }

  var milliseconds: Int { samples.count * 1000 / 16000 }

  // AVAudioPlayer needs a container. Keep the entire mono PCM16 WAV in memory.
  var wav: Data {
    let bytes = UInt32(samples.count * 2)
    var data = Data("RIFF".utf8)
    func append<T: FixedWidthInteger>(_ value: T) {
      withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    append(36 + bytes)
    data.append(contentsOf: "WAVEfmt ".utf8)
    append(UInt32(16))
    append(UInt16(1))
    append(UInt16(1))
    append(UInt32(16000))
    append(UInt32(32000))
    append(UInt16(2))
    append(UInt16(16))
    data.append(contentsOf: "data".utf8)
    append(bytes)
    samples.withUnsafeBytes { data.append(contentsOf: $0) }
    return data
  }

  @MainActor func play(volume: Float = 1) async throws {
    try PlaygroundAudio.acquire()
    defer { PlaygroundAudio.release() }
    let session = AVAudioSession.sharedInstance()
    let previous = (session.category, session.mode, session.categoryOptions)
    try session.setCategory(.playback, mode: .spokenAudio)
    defer {
      try? session.setActive(false, options: .notifyOthersOnDeactivation)
      try? session.setCategory(previous.0, mode: previous.1, options: previous.2)
    }
    try session.setActive(true)
    let player = try AVAudioPlayer(data: wav)
    player.volume = volume
    defer { player.stop() }
    try Task.checkCancellation()
    guard player.play() else { throw LabError("Could not play speech. Check the output device and retry.") }
    while player.isPlaying { try await Task.sleep(for: .milliseconds(40)) }
  }
}

struct SynthesisLab: View {
  let voice: Synthesis
  let root: URL
  let admission: HostAdmission
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @State private var text = sampleText
  @State private var clip: SpeechClip?
  @State private var playback: Task<Void, Never>?
  @State private var message: String?

  private func stop() { playback?.cancel() }

  var body: some View {
    Section("Text to speech · MMS English · CPU") {
      TextField("English sentence", text: $text, axis: .vertical)
      Text("Up to 100 characters · Noncommercial use only").font(.footnote)
      Button("Synthesize speech") {
        let input = text
        start {
          message = nil
          clip = nil
          let speech = try await voice.render(root: root, admission: admission, text: input)
          try Task.checkCancellation()
          if phase != .background && input == text { clip = speech }
        }
      }.disabled(playback != nil)
      if let clip {
        Text("Speech ready · \(String(clip.milliseconds)) ms · 16 kHz mono").accessibilityIdentifier("speechReady")
        if playback != nil {
          Button("Stop playback") { stop() }
        } else {
          Button("Play speech") {
            message = nil
            playback = Task {
              defer { playback = nil }
              do { try await clip.play() }
              catch is CancellationError {}
              catch { message = error.localizedDescription }
            }
          }
        }
      }
      if let message { Text(message) }
    }
    .onChange(of: text) { _ in stop(); clip = nil; message = nil }
    .onChange(of: phase) {
      if $0 != .active { stop() }
      if $0 == .background { text = sampleText; clip = nil }
    }
    .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.routeChangeNotification)) {
      if ($0.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt) == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { stop() }
    }
    .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in stop() }
    .onDisappear { stop() }
  }
}
