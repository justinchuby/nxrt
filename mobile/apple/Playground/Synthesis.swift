import PlaygroundKit
import AVFoundation
import NXRT
import NXRTWorkflow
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

  func render(root: URL, admission: ConcurrencyLimiter, text: String) async throws -> SpeechClip {
    try Task.checkCancellation()
    let waveform = try await Stage.withModel("mms", model.open(in: root), maxLoadBytes: 128_000_000,
                                             admission: admission, sidecar: (vocab.open(in: root), "vocab.json")) { owner in
      let voice = try await owner.prepareSynthesis()
      return try await voice.synthesize(text)
    }
    try Task.checkCancellation()
    return try SpeechClip(waveform.samples, rate: waveform.sampleRate)
  }
}

struct SpeechClip: Sendable {
  let samples: [Int16]

  let rate: Int

  init(_ output: Tensor, rate: Int) throws {
    self.rate = rate
    guard (8000...192000).contains(rate), let values = try? output.floats(),
          output.shape == [1, Int64(values.count)], (1...(rate * 30)).contains(values.count),
          values.allSatisfy(\.isFinite), values.contains(where: { abs($0) > 0.001 }) else {
      throw LabError("Expected up to 30 seconds of audible mono speech. Try a shorter English sentence.")
    }
    samples = values.map { Int16(max(-1, min(1, $0)) * 32767) }
  }

  var milliseconds: Int { samples.count * 1000 / rate }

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
    append(UInt32(rate))
    append(UInt32(rate * 2))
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
  let admission: ConcurrencyLimiter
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
        let clock = clip.rate % 1000 == 0 ? "\(clip.rate / 1000) kHz" : "\(clip.rate) Hz"
        Text("Speech ready · \(String(clip.milliseconds)) ms · \(clock) mono").accessibilityIdentifier("speechReady")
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
