import XCTest

final class PlaygroundUITests: XCTestCase {
  @MainActor
  func testBundledGraph() {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Tensor Lab"].tap()
    XCTAssertTrue(app.staticTexts["Output Y"].waitForExistence(timeout: 10))
    XCTAssertTrue(app.staticTexts["0     0     2     3"].exists)
  }

  @MainActor
  func testDigitsDownloadAndRelaunch() throws {
    let app = XCUIApplication()
    app.launch()
    let install = app.buttons["Download from Hugging Face"]
    if !install.waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Delete model"].exists,
                    "Use a clean simulator so the test never deletes an existing model.")
      return XCTFail("No download or installed model action. " + app.debugDescription)
    }
    install.tap()
    let recognize = app.buttons["Recognize"]
    XCTAssertTrue(recognize.waitForExistence(timeout: 40), app.debugDescription)
    for pass in 0...1 {
      if pass == 1 {
        app.terminate()
        app.launch()
      }
      let board = app.descendants(matching: .any)["digitCanvas"]
      XCTAssertTrue(board.waitForExistence(timeout: 8))
      let top = board.coordinate(withNormalizedOffset: CGVector(dx: 0.515, dy: 0.16))
      let bottom = board.coordinate(withNormalizedOffset: CGVector(dx: 0.515, dy: 0.84))
      top.press(forDuration: 0.15, thenDragTo: bottom)
      XCTAssertTrue(recognize.isEnabled)
      recognize.tap()
      let prediction = app.staticTexts["prediction"]
      XCTAssertTrue(prediction.waitForExistence(timeout: 8))
      XCTAssertEqual(prediction.label, "Prediction  1")
    }
    app.buttons["Delete model"].tap()
    XCTAssertTrue(install.waitForExistence(timeout: 5))
  }
}
