#if DEBUG
@testable import Playground
import XCTest

final class RunMemoryTests: XCTestCase {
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
