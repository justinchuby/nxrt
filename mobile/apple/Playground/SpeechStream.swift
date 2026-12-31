import PlaygroundKit
import AVFoundation
import NXRT
import NXRTHub
import os

/// NeMo has no cache inputs. Replace the draft with a new prediction over
/// the complete prefix. Only these snapshots may be coalesced, never PCM.
struct SpeechWindow: Sendable {
  let samples: [Float]
  let rate: Int
  let final: Bool

  func waveform() throws -> Tensor {
    guard (8000...192000).contains(rate), samples.count <= 10 * rate else { throw LabError("Invalid audio window.") }
    let length = samples.count * 16_000 / rate
    guard (1600...160_000).contains(length) else {
      throw LabError("Speak for at least 0.1 seconds before finishing.")
    }
    if rate == 16_000 { return Tensor(samples, shape: [1, Int64(length)]) }
    guard let input = AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 1),
          let output = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1),
          let converter = AVAudioConverter(from: input, to: output),
          let pcm = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: AVAudioFrameCount(samples.count)),
          let result = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: AVAudioFrameCount(length)),
          let src = pcm.floatChannelData?[0], let dst = result.floatChannelData?[0] else {
      throw LabError("Cannot convert microphone audio. Choose a WAV instead.")
    }
    pcm.frameLength = pcm.frameCapacity
    src.update(from: samples, count: samples.count)
    let source = ConverterInput(pcm)
    var error: NSError?
    let status = converter.convert(to: result, error: &error) { _, state in source.take(state) }
    if let error { throw error }
    guard status != .error, result.frameLength == length else { throw LabError("Incomplete microphone audio.") }
    return Tensor(Array(UnsafeBufferPointer(start: dst, count: length)), shape: [1, Int64(length)])
  }
}

// The converter pulls synchronously on one worker. End the finite input
// explicitly so it can flush its resampling filter at the end of the clip.
final class ConverterInput: @unchecked Sendable {
  private var buffer: AVAudioPCMBuffer?
  init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }
  func take(_ status: UnsafeMutablePointer<AVAudioConverterInputStatus>, end: AVAudioConverterInputStatus = .endOfStream) -> AVAudioBuffer? {
    status.pointee = buffer == nil ? end : .haveData
    defer { buffer = nil }
    return buffer
  }
}

// Recording and playback share one process-wide AVAudioSession across scenes.
enum PlaygroundAudio {
  private static let inUse = OSAllocatedUnfairLock(initialState: false)

  static func acquire() throws {
    let acquired = inUse.withLock { busy in
      guard !busy else { return false }
      busy = true
      return true
    }
    guard acquired else { throw LabError("Finish recording or playback in the other window first.") }
  }

  static func release() { inUse.withLock { $0 = false } }
}

// Silence is valid audio. Only missing callbacks should expire a live recording.
struct MicrophoneWatchdog: Sendable {
  private let last = OSAllocatedUnfairLock(initialState: ContinuousClock.now)

  func received() { last.withLock { $0 = .now } }

  func monitor(_ writer: SpeechStream.Blocks.Continuation, timeout: Duration = .seconds(3)) async throws {
    while true {
      let deadline = last.withLock { $0 + timeout }
      try await Task.sleep(until: deadline, clock: .continuous)
      if last.withLock({ $0 + timeout <= .now }) {
        writer.finish(throwing: LabError("Microphone timed out. Check audio input and retry."))
        return
      }
    }
  }
}

enum SpeechStream {
  typealias Blocks = AsyncThrowingStream<[Float], Error>
  typealias Windows = AsyncThrowingStream<SpeechWindow, Error>
  typealias Ready = @MainActor @Sendable (@escaping @Sendable () -> Void) -> Void
  typealias Update = @MainActor @Sendable (String, Int, Bool) -> Void

  static func authorize() async throws {
    let denied = LabError("Microphone access denied. Allow it in Settings or choose a WAV.")
    #if DEBUG && targetEnvironment(simulator)
    if ProcessInfo.processInfo.environment["NXRT_TEST_MIC_DENIED"] == "1" { throw denied }
    #endif
    guard await AVCaptureDevice.requestAccess(for: .audio) else { throw denied }
  }

  static func collect(_ blocks: Blocks, rate: Int, into windows: Windows.Continuation) async throws {
    guard (8000...192000).contains(rate) else { throw LabError("Unsupported microphone sample rate.") }
    var samples: [Float] = []
    samples.reserveCapacity(10 * rate)
    var next = rate
    for try await block in blocks {
      try Task.checkCancellation()
      samples.append(contentsOf: block.prefix(10 * rate - samples.count))
      if samples.count == 10 * rate { break }
      if samples.count >= next {
        windows.yield(SpeechWindow(samples: samples, rate: rate, final: false))
        next = (samples.count / rate + 1) * rate
      }
    }
    try Task.checkCancellation()
    windows.yield(SpeechWindow(samples: samples, rate: rate, final: true))
    windows.finish()
  }

  private static func capture(sample: Bool, ready: Ready, into windows: Windows.Continuation) async throws {
    let pcm = sample ? try Speech.waveform(Speech.resource("brother.wav")).floats() : nil
    try await input(pcm, ready: ready) { blocks, rate in
      try await collect(blocks, rate: rate, into: windows)
    }
  }

  static func input(_ sample: [Float]?, ready: Ready, capacity: Int = 64,
                    consume: (Blocks, Int) async throws -> Void) async throws {
    if let pcm = sample {
      // A file can pause between reads. Use absolute deadlines so a slow
      // prediction skips the delay without dropping any source samples.
      let cursor = OSAllocatedUnfairLock<Int?>(initialState: 0)
      await ready { cursor.withLock { $0 = nil } }
      let origin = ContinuousClock.now
      let playback = Blocks(unfolding: {
        try Task.checkCancellation()
        guard let start = cursor.withLock({ $0 }), start < pcm.count else { return nil }
        let end = min(start + 1600, pcm.count)
        try await Task.sleep(until: origin + .milliseconds(end / 16), clock: .continuous)
        let accepted = cursor.withLock { position in
          guard position == start else { return false }
          position = end
          return true
        }
        return accepted ? Array(pcm[start..<end]) : nil
      })
      try await consume(playback, 16_000)
      return
    }

    let (blocks, writer) = Blocks.makeStream(bufferingPolicy: .bufferingOldest(capacity))
    defer { writer.finish() }
    try Task.checkCancellation()
    try PlaygroundAudio.acquire()
    defer { PlaygroundAudio.release() }
    let audio = AVAudioSession.sharedInstance()
    let previous = (audio.category, audio.mode, audio.categoryOptions)
    try audio.setCategory(.record, mode: .measurement)
    defer {
      try? audio.setActive(false, options: .notifyOthersOnDeactivation)
      try? audio.setCategory(previous.0, mode: previous.1, options: previous.2)
    }
    try audio.setActive(true)
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    guard (8000...192000).contains(format.sampleRate), format.channelCount > 0,
          format.commonFormat == .pcmFormatFloat32, !format.isInterleaved else {
      throw LabError("Microphone unavailable. Choose a WAV instead.")
    }
    let rate = Int(format.sampleRate)
    let watchdog = MicrophoneWatchdog()
    input.installTap(onBus: 0, bufferSize: 2048, format: format) { buffer, _ in
      guard let channel = buffer.floatChannelData?[0], buffer.format.sampleRate == Double(rate) else {
        writer.finish(throwing: LabError("Audio route changed. Start again."))
        return
      }
      guard buffer.frameLength > 0 else { return }
      watchdog.received()
      let block = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
      if case .dropped = writer.yield(block) {
        writer.finish(throwing: LabError("Audio input overrun. Try again."))
      }
    }
    defer { engine.stop(); input.removeTap(onBus: 0) }
    try Task.checkCancellation()
    try engine.start()
    await ready { writer.finish() }
    let timeout = Task { try await watchdog.monitor(writer) }
    defer { timeout.cancel() }
    try await consume(blocks, rate)
  }

  static func run(sample: Bool, pin: HubArtifact, root: URL, admission: HostAdmission,
                  ready: @escaping Ready, update: @escaping Update) async throws {
    let path = try pin.open(in: root)
    let tokens = try Speech.tokens()
    let features = try await Stage.load("nemoFeatures", Speech.resource("nemo_features.onnx.textproto"),
                                          maxLoadBytes: 30_000_000, admission: admission)
    do {
      let recognizer = try await Stage.load("nemo", path, maxLoadBytes: 30_000_000, admission: admission)
      do {
        try await withThrowingTaskGroup(of: Void.self) { group in
          let (windows, writer) = Windows.makeStream(bufferingPolicy: .bufferingNewest(1))
          group.addTask {
            do { try await capture(sample: sample, ready: ready, into: writer) }
            catch { writer.finish(throwing: error) }
          }
          for try await window in windows {
            try Task.checkCancellation()
            let signal = try window.waveform()
            let inputs = try await features.run(["pcm": signal], outputs: ["audio_signal", "length"])
            try Task.checkCancellation()
            let result = try await recognizer.run(inputs, outputs: ["logprobs"])
            let text = try Speech.decode(result, tokens: tokens)
            try Task.checkCancellation()
            await update(text, Int(signal.shape[1]), window.final)
          }
        }
      } catch {
        await recognizer.close()
        throw error
      }
      await recognizer.close()
    } catch {
      await features.close()
      throw error
    }
    await features.close()
  }
}
