import AVFoundation
import NXRT
import NXRTHub
import SwiftUI
import UniformTypeIdentifiers

private enum SpeechError: LocalizedError {
  case audio, model
  var errorDescription: String? {
    switch self {
    case .audio: "Choose a mono 16 kHz PCM16 WAV recording from 0.1 to 10 seconds."
    case .model: "Expected NeMo English CTC scores and matching token list."
    }
  }
}

private enum Speech {
  static func resource(_ name: String) throws -> URL {
    guard let url = Bundle.main.url(forResource: name, withExtension: nil) else { throw SpeechError.model }
    return url
  }

  static func waveform(_ url: URL) throws -> Tensor {
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let format = file.fileFormat
    guard format.sampleRate == 16_000, format.channelCount == 1,
          format.commonFormat == .pcmFormatInt16,
          (1600...160_000).contains(file.length),
          let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))
    else { throw SpeechError.audio }
    try file.read(into: buffer)
    guard buffer.frameLength == file.length, let samples = buffer.floatChannelData?[0] else {
      throw SpeechError.audio
    }
    return Tensor(Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength))),
                  shape: [1, file.length])
  }

  static func run(_ path: URL, admission: HostAdmission, inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    let session = try await Session.load(path, maxLoadBytes: 30_000_000, admission: admission)
    do {
      let result = try await session.run(inputs, outputs: outputs)
      await session.close()
      return result
    } catch {
      await session.close()
      throw error
    }
  }

  static func transcribe(_ file: URL, pin: HubArtifact, root: URL, admission: HostAdmission) async throws -> String {
    let samples = try waveform(file)
    let path = try pin.open(in: root)
    let features = try await run(resource("nemo_features.onnx.textproto"),
                                 admission: admission, inputs: ["pcm": samples], outputs: ["audio_signal", "length"])
    let result = try await run(path, admission: admission, inputs: features, outputs: ["logprobs"])
    let tokens = try String(contentsOf: resource("nemo_tokens.txt"), encoding: .utf8)
      .split(separator: "\n").map { $0.prefix { $0 != " " } }
    guard tokens.count == 1025, tokens.last == "<blk>",
          let logits = result["logprobs"], logits.shape.count == 3,
          logits.shape[0] == 1, logits.shape[2] == Int64(tokens.count) else { throw SpeechError.model }
    let values = try logits.floats()
    guard values.count.isMultiple(of: tokens.count), values.allSatisfy(\.isFinite) else { throw SpeechError.model }
    let blank = tokens.count - 1
    var previous = blank
    var text = ""
    for offset in stride(from: 0, to: values.count, by: tokens.count) {
      var best = 0
      for i in 1..<tokens.count where values[offset + i] > values[offset + best] { best = i }
      if best != previous && best != blank { text += tokens[best] }
      previous = best
    }
    return text.replacingOccurrences(of: "▁", with: " ").trimmingCharacters(in: .whitespaces)
  }
}

struct SpeechLab: View {
  static let pin: HubArtifact? = try? HubArtifact(
    descriptor: Data(contentsOf: Speech.resource("nemo.json")), maxBytes: 30_000_000)
  let pin: HubArtifact
  let root: URL
  let admission: HostAdmission
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var picker = false
  @State private var text: String?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section("English transcription · CPU") {
      Text("Mono 16 kHz PCM16 WAV · 0.1–10 seconds. Recordings stay on this device.").font(.footnote)
      Button("Transcribe sample") { predict(nil) }
      Button("Choose WAV") { picker = true }
        .fileImporter(isPresented: $picker, allowedContentTypes: [.wav]) { file in predict(file) }
      if let text {
        Text(text.isEmpty ? "No speech detected" : text).textSelection(.enabled)
          .accessibilityIdentifier("transcript")
      }
      DisclosureGroup("Credits") {
        Text((try? String(contentsOf: Speech.resource("Speech-Credits.txt"), encoding: .utf8)) ?? "")
          .font(.footnote).textSelection(.enabled)
      }
    }
    .onChange(of: phase) { if $0 == .background { text = nil } }
  }

  private func predict(_ selection: Result<URL, Error>?) {
    text = nil
    start {
      let url = try selection?.get() ?? Speech.resource("brother.wav")
      let result = try await Speech.transcribe(url, pin: pin, root: root, admission: admission)
      try Task.checkCancellation()
      text = result
    }
  }
}
