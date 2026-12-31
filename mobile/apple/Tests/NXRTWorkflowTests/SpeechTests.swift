#if targetEnvironment(simulator)
import Foundation
import NXRT
import NXRTWorkflow
import Testing

@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_SPEECH_FIXTURES"] != nil))
func speechWindows() async throws {
  let path = try #require(ProcessInfo.processInfo.environment["NXRT_SPEECH_FIXTURES"])
  let root = URL(fileURLWithPath: path)
  let model = try await Model.inspect(root.appendingPathComponent("speech.nxrtpackage"))
  let speech = try await model.prepareSpeech()
  var options = SpeechModel.Options(sampleRate: 16000, maxWindowSamples: 560000)
  options.origin = 12345
  options.timing = true
  options.queueItems = 1
  let idle = AsyncStream<[Float]> { _ in }
  let (traces, sink) = AsyncStream<StreamMetrics>.makeStream(bufferingPolicy: .bufferingNewest(1))
  var metrics = traces.makeAsyncIterator()
  try await speech.withCaptions(idle, options: options, onMetrics: { sink.yield($0) }) { _ in }
  let cancelled = await metrics.next()
  #expect(cancelled?.cancellationToOutcomeNs != nil)
  #expect(cancelled?.firstPublicationNs == nil)
  for (locale, phrase, first) in [
    ("en", "yellow lamps", UInt64(18585)), ("zh", "研究", 17465), ("ja", "看板", 41785)
  ] {
    let data = try Data(contentsOf: root.appendingPathComponent(locale + ".pcm"))
    let pcm = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    let source = AsyncStream<[Float]> { sink in
      for i in stride(from: 0, to: pcm.count, by: 272) {
        sink.yield(Array(pcm[i..<min(i + 272, pcm.count)]))
      }
      sink.finish()
    }
    let windows = try await speech.withCaptions(source, options: options, onMetrics: { sink.yield($0) }) { captions in
      var result = [CaptionWindow]()
      for try await window in captions { result.append(window) }
      return result
    }
    let trace = await metrics.next()
    #expect(trace?.input.accepted == UInt64((pcm.count + 271) / 272))
    #expect(trace?.input.peakItems == 1)
    #expect(trace?.output.accepted == 1)
    #expect(trace?.output.peakItems == 1)
    #expect(trace?.firstPublicationNs != nil)
    #expect(trace?.cancellationToOutcomeNs == nil)
    #expect(windows.count == 1)
    let window = try #require(windows.first)
    #expect(window.transcript.contains(phrase))
    #expect(window.stop == .end)
    #expect(window.coverage == options.origin..<(options.origin + UInt64(pcm.count)))
    #expect(window.units?.first?.samples.lowerBound == first)
    if locale == "en" {
      let expanded = pcm.flatMap { [$0, $0, $0] } + [Float.zero]
      let audio = AsyncStream<[Float]> { sink in sink.yield(expanded); sink.finish() }
      var conversion = options
      conversion.sampleRate = 48000
      conversion.inputBytes = expanded.count * MemoryLayout<Float>.size
      conversion.resample = true
      let converted = try await speech.withCaptions(audio, options: conversion) { captions in
        var iterator = captions.makeAsyncIterator()
        return try await iterator.next()
      }
      let result = try #require(converted)
      #expect(result.sampleRate == 48000)
      #expect(result.transcript.contains(phrase))
      #expect(result.coverage == options.origin..<(options.origin + UInt64(expanded.count)))
      let units = try #require(result.units)
      #expect(units.allSatisfy { $0.samples.lowerBound >= result.coverage.lowerBound &&
        $0.samples.upperBound <= result.coverage.upperBound })
    }
  }
  await model.close()
}
#endif
