#if DEBUG
@testable import Playground
import XCTest

final class RunMetricsTests: XCTestCase {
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
    let timing = SpeechTiming(frames: 32_640, input: .milliseconds(20), features: .milliseconds(190),
                              recognition: .milliseconds(800), decoding: .milliseconds(10))
    XCTAssertEqual(timing.audioSeconds, 2.04, accuracy: 1e-12)
    XCTAssertEqual(timing.elapsed, .milliseconds(1020))
    XCTAssertEqual(timing.realTimeFactor, 0.5, accuracy: 1e-12)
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
