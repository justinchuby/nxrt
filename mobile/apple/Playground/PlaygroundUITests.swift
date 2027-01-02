import XCTest

final class PlaygroundUITests: XCTestCase {
  @MainActor
  func testBundledGraph() {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Tensor Lab"].tap()
    XCTAssertTrue(app.staticTexts["Output Y"].waitForExistence(timeout: 10))
    XCTAssertEqual(app.staticTexts["tensorResult"].label, "Y1 equals 0, Y2 equals 0, Y3 equals 2, Y4 equals 3")
  }

  @MainActor
  func testLargeTensorControls() {
    let app = XCUIApplication()
    app.launchArguments += ["-UIPreferredContentSizeCategoryName", "UICTContentSizeCategoryAccessibilityXXXL"]
    app.launch()
    app.tabBars.buttons["Tensor Lab"].tap()
    let slider = app.sliders["Input 1"]
    for _ in 0..<4 where !slider.exists { app.swipeUp() }
    XCTAssertTrue(slider.waitForExistence(timeout: 8))
    XCTAssertEqual(slider.value as? String, "-1")
    slider.adjust(toNormalizedSliderPosition: 1)
    XCTAssertEqual(slider.value as? String, "10")
    let run = app.buttons["Run on device"]
    for _ in 0..<4 where !run.exists { app.swipeUp() }
    run.tap()
    let last = app.staticTexts["Y4 = 3"]
    for _ in 0..<4 where !last.exists { app.swipeUp() }
    XCTAssertTrue(last.waitForExistence(timeout: 5))
    XCTAssertTrue(app.staticTexts["Y1 = 10"].exists)
  }

  @MainActor
  func testExploreScenarios() throws {
    let app = XCUIApplication()
    app.launch()
    XCTAssertTrue(app.staticTexts["Choose a scenario"].waitForExistence(timeout: 8))
    XCTAssertFalse(app.descendants(matching: .any)["digitCanvas"].exists)
    app.buttons["scenario.captions"].tap()
    let install = app.buttons["Download Nano"]
    if !install.waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Stream three languages"].exists || app.buttons["raiseModelLimit"].exists, "Preserve installed models.")
      return XCTFail(app.debugDescription)
    }
    XCTAssertFalse(install.isEnabled)
    app.buttons["raiseModelLimit"].tap()
    XCTAssertTrue(install.isEnabled)
    XCTAssertFalse(app.buttons["Download MobileNetV2"].exists)
    app.navigationBars.buttons.firstMatch.tap()
    app.buttons["Generate art"].tap()
    XCTAssertTrue(app.buttons["Download Kolam Kala"].waitForExistence(timeout: 5)
      || app.buttons["Generate pattern"].exists)
    XCTAssertFalse(app.buttons["Download Nano"].exists)
  }

  @MainActor
  func testExploreInstalledArt() throws {
    let app = XCUIApplication()
    app.launch()
    let art = app.buttons["Generate art"]
    XCTAssertTrue(art.waitForExistence(timeout: 8))
    art.tap()
    let download = app.buttons["Download Kolam Kala"]
    let generate = app.buttons["Generate pattern"]
    if !download.waitForExistence(timeout: 4) {
      try XCTSkipIf(generate.exists, "Preserve existing installs.")
      return XCTFail(app.debugDescription)
    }
    download.tap()
    XCTAssertTrue(generate.waitForExistence(timeout: 60))
    generate.tap()
    let summary = app.staticTexts["patternSummary"]
    XCTAssertTrue(summary.waitForExistence(timeout: 12))
    XCTAssertEqual(summary.label, "Seed 1 · 1738 bright pixels")
    app.navigationBars.buttons.firstMatch.tap()
    art.tap()
    XCTAssertTrue(generate.waitForExistence(timeout: 8))
    XCTAssertFalse(download.exists)
    app.tabBars.buttons["Models"].tap()
    let delete = app.buttons["Delete from Models"]
    let source = app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", "ai-journey-india/kolam-kala-dcgan")).firstMatch
    guard app.buttons["Library (1)"].waitForExistence(timeout: 8), source.exists,
          delete.exists else {
      return XCTFail("Expected only the newly installed Kolam model. Left the library untouched.")
    }
    delete.tap()
    XCTAssertTrue(app.buttons["Add bundled ReLU"].waitForExistence(timeout: 8))
    app.tabBars.buttons["Explore"].tap()
    XCTAssertTrue(download.waitForExistence(timeout: 8))
  }

  @MainActor
  private func openDigits(_ app: XCUIApplication) {
    let digits = app.buttons["Recognize digits"]
    XCTAssertTrue(app.staticTexts["Choose a scenario"].waitForExistence(timeout: 8))
    if !digits.isHittable { app.swipeUp() }
    digits.tap()
  }

  @MainActor
  func testDigitsDownloadAndRelaunch() throws {
    let app = XCUIApplication()
    app.launch()
    openDigits(app)
    let install = app.buttons["Download from Hugging Face"]
    if !install.waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Recognize"].exists,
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
        app.tabBars.buttons["Models"].tap()
        let file = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "mnist-12.onnx ·")).firstMatch
        XCTAssertTrue(file.waitForExistence(timeout: 8), app.debugDescription)
        app.tabBars.buttons["Explore"].tap()
        openDigits(app)
      }
      let board = app.descendants(matching: .any)["digitCanvas"]
      XCTAssertTrue(board.waitForExistence(timeout: 8))
      let top = board.coordinate(withNormalizedOffset: CGVector(dx: 0.515, dy: 0.16))
      let bottom = board.coordinate(withNormalizedOffset: CGVector(dx: 0.515, dy: 0.84))
      if pass == 0 {
        top.press(forDuration: 0.15, thenDragTo: bottom)
      } else {
        app.buttons["Use sample 1"].tap()
        XCTAssertEqual(board.value as? String, "Drawing present")
      }
      XCTAssertTrue(recognize.isEnabled)
      recognize.tap()
      let prediction = app.staticTexts["prediction"]
      XCTAssertTrue(prediction.waitForExistence(timeout: 8))
      XCTAssertEqual(prediction.label, "Prediction  1")
      XCTAssertTrue(app.staticTexts["Top predictions"].exists)
    }
    app.buttons["digitDetails"].tap()
    app.buttons["Delete model"].tap()
    app.buttons["Remove download"].tap()
    XCTAssertTrue(install.waitForExistence(timeout: 5))
  }
}

extension PlaygroundUITests {
  @MainActor
  private func reviewHubFile(_ app: XCUIApplication) throws -> XCUIElement {
    let license = app.staticTexts["hubLicense"]
    if !license.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(license.waitForExistence(timeout: 30), app.debugDescription)
    let install = app.buttons["Install model"]
    if !install.exists || !install.isHittable { app.swipeUp() }
    return try XCTUnwrap(install.waitForExistence(timeout: 5) ? install : nil, app.debugDescription)
  }

  @MainActor
  func testPublicModel() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let resolve = app.buttons["Check Hub file"]
    if !resolve.waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve the user's installed model.")
      return XCTFail(app.debugDescription)
    }
    resolve.tap()
    try reviewHubFile(app).tap()
    let inspect = app.buttons["Inspect model"]
    XCTAssertTrue(inspect.waitForExistence(timeout: 40), app.debugDescription)
    app.buttons["Add model"].tap()
    app.buttons["Add bundled ReLU"].tap()
    let library = app.buttons["Library (2)"]
    XCTAssertTrue(library.waitForExistence(timeout: 5), app.debugDescription)
    inspect.tap()
    XCTAssertTrue(app.staticTexts["IR 11 · opset 29"].waitForExistence(timeout: 5), app.debugDescription)
    app.terminate()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    XCTAssertTrue(library.waitForExistence(timeout: 5))
    library.tap()
    XCTAssertTrue(app.navigationBars["Saved models"].waitForExistence(timeout: 5), app.debugDescription)
    app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "mnist-12.onnx ·")).firstMatch.tap()
    inspect.tap()
    XCTAssertTrue(app.staticTexts["IR 7 · opset 12"].waitForExistence(timeout: 10), app.debugDescription)
    let run = app.buttons["Run locally"]
    if !run.exists { app.swipeUp() }
    XCTAssertTrue(run.waitForExistence(timeout: 10), app.debugDescription)
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let output = app.staticTexts["modelResult"]
    if !output.waitForExistence(timeout: 2) { app.swipeUp(velocity: .slow) }
    XCTAssertTrue(output.waitForExistence(timeout: 15), app.debugDescription)
    XCTAssertTrue(output.label.contains("Device · cpu:0"))
    XCTAssertTrue(output.label.contains("Plus214_Output_0 · [1, 10] · 40 bytes"))
    let measure = app.buttons["Measure 5 runs"]
    if !measure.isHittable { app.swipeUp() }
    measure.tap()
    let timings = app.staticTexts["runMeasurements"]
    if !timings.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(timings.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertTrue(timings.label.contains("cpu · 5 runs"))
    XCTAssertTrue(timings.label.contains("call limit"))
    XCTAssertTrue(timings.label.contains("Process lifetime peak RSS"))
    XCTAssertTrue(timings.label.contains("Largest post-run RSS"))
    XCTAssertFalse(timings.label.contains("Largest post-run RSS · unavailable"))
    XCTAssertTrue(timings.label.contains("Warm 4 (ms)"))
    let extended = app.buttons["Measure 51 runs"]
    // A partially visible row behind the navigation bar can report as hittable.
    if !extended.exists || !extended.isHittable || extended.frame.midY < app.frame.height * 0.2 {
      app.swipeDown(velocity: .slow)
    }
    extended.tap()
    for _ in 0..<3 {
      if timings.waitForExistence(timeout: 2), timings.label.contains("Warm 50 (ms)") { break }
      app.swipeUp(velocity: .slow)
    }
    guard timings.waitForExistence(timeout: 10) else { return XCTFail(app.debugDescription) }
    XCTAssertTrue(timings.label.contains("Warm 50 (ms)"))
    XCTAssertTrue(timings.label.contains("p95"))
    library.tap()
    XCTAssertTrue(app.navigationBars["Saved models"].waitForExistence(timeout: 5), app.debugDescription)
    app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "relu.onnx.textproto ·")).firstMatch.tap()
    XCTAssertFalse(timings.exists)
    XCTAssertFalse(run.exists)
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(app.buttons["Library (1)"].waitForExistence(timeout: 5))
    inspect.tap()
    XCTAssertTrue(app.staticTexts["IR 7 · opset 12"].waitForExistence(timeout: 5))
    let compare = app.buttons["Compare 5 runs with CPU"]
    // SwiftUI materializes the lower rows as the form scrolls.
    for _ in 0..<3 where !compare.exists || !compare.isHittable {
      app.swipeUp(velocity: .slow)
    }
    XCTAssertTrue(compare.exists && compare.isHittable, app.debugDescription)
    compare.tap()
    if !output.waitForExistence(timeout: 2) { app.swipeUp(velocity: .slow) }
    XCTAssertTrue(output.waitForExistence(timeout: 15))
    XCTAssertTrue(output.label.contains("Plus214_Output_0 · [1, 10] · 40 bytes"))
    if !timings.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(timings.waitForExistence(timeout: 15), app.debugDescription)
    XCTAssertTrue(timings.label.contains("Replay · mnist-zero-v1"), timings.label)
    let delete = app.buttons["Delete from Models"]
    for _ in 0..<3 where !delete.isHittable { app.swipeDown() }
    XCTAssertTrue(delete.waitForExistence(timeout: 5) && delete.isEnabled, app.debugDescription)
    delete.tap()
    XCTAssertTrue(resolve.waitForExistence(timeout: 5), app.debugDescription)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testStateLab() {
    let app = XCUIApplication()
    app.launch()
    func expect(_ text: String) {
      XCTAssertTrue(app.staticTexts[text].waitForExistence(timeout: 8), app.debugDescription)
    }
    app.tabBars.buttons["State Lab"].tap()
    expect("Step 0 · 3")
    app.buttons["Add 2"].tap()
    expect("Step 1 · 5")
    app.buttons["Save branch"].tap()
    expect("Saved · Step 1 · 5")
    app.buttons["Add 2"].tap()
    expect("Step 2 · 7")
    app.buttons["Restore branch"].tap()
    expect("Step 1 · 5")
    app.buttons["Subtract 1"].tap()
    expect("Step 2 · 4")
    app.buttons["Reset state"].tap()
    expect("Step 0 · 3")
    XCTAssertFalse(app.buttons["Restore branch"].isEnabled)
    app.buttons["KV attention"].tap()
    expect("Step 0 · Empty")
    app.buttons["Append [2, 4]"].tap()
    expect("Step 1 · 2, 4")
    app.buttons["Append [0, 0]"].tap()
    expect("Step 2 · 1, 2")
    XCUIDevice.shared.press(.home)
    XCTAssertTrue(app.wait(for: .runningBackground, timeout: 8))
    app.activate()
    expect("Step 0 · Empty")
    app.buttons["Append [2, 4]"].tap()
    expect("Step 1 · 2, 4")
    app.tabBars.buttons["Tensor Lab"].tap()
    app.tabBars.buttons["State Lab"].tap()
    expect("Step 0 · Empty")
  }
}

extension PlaygroundUITests {
  #if DEBUG && targetEnvironment(simulator)
  @MainActor
  func testLiveCamera() throws {
    let app = XCUIApplication()
    func launch(_ fixture: String) {
      app.launchEnvironment["NXRT_TEST_CAMERA"] = fixture
      app.launch()
      app.tabBars.buttons["Models"].tap()
    }
    func tap(_ name: String) {
      let button = app.buttons[name]
      if !button.waitForExistence(timeout: 2) || !button.isHittable { app.swipeUp() }
      XCTAssertTrue(button.waitForExistence(timeout: 5), app.debugDescription)
      button.tap()
    }
    launch("frames")
    if !app.buttons["Download MobileNetV2"].waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    tap("Download MobileNetV2")
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 75), app.debugDescription)
    func classify() {
      tap("Start live camera")
      XCTAssertTrue(app.buttons["Stop camera"].waitForExistence(timeout: 8), app.debugDescription)
      let labels = app.staticTexts["photoLabels"]
      if !labels.waitForExistence(timeout: 3) { app.swipeUp() }
      XCTAssertTrue(labels.waitForExistence(timeout: 15), app.debugDescription)
      XCTAssertTrue(labels.label.contains("cat") || labels.label.contains("tabby"), labels.label)
      let count = app.staticTexts["cameraFrames"]
      if !count.exists { app.swipeUp() }
      XCTAssertTrue(count.waitForExistence(timeout: 5), app.debugDescription)
      let repeated = XCTNSPredicateExpectation(predicate: NSPredicate(format: "label != 'Classified frames 1'"), object: count)
      XCTAssertEqual(XCTWaiter.wait(for: [repeated], timeout: 8), .completed)
    }
    classify()
    app.buttons["Stop camera"].tap()
    XCTAssertTrue(app.buttons["Start live camera"].waitForExistence(timeout: 8))
    XCTAssertFalse(app.staticTexts["photoLabels"].exists)
    classify()
    XCUIDevice.shared.press(.home)
    XCTAssertTrue(app.wait(for: .runningBackground, timeout: 8))
    app.activate()
    XCTAssertTrue(app.buttons["Start live camera"].waitForExistence(timeout: 8))
    XCTAssertFalse(app.staticTexts["photoLabels"].exists)
    for (mode, expected) in [("denied", "Camera access denied"), ("unavailable", "Rear camera unavailable")] {
      app.terminate()
      launch(mode)
      XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 10))
      tap("Start live camera")
      let message = app.staticTexts["cameraError"]
      if !message.waitForExistence(timeout: 2) { app.swipeUp() }
      XCTAssertTrue(message.waitForExistence(timeout: 5), app.debugDescription)
      XCTAssertTrue(message.label.contains(expected), message.label)
      XCTAssertTrue(app.buttons["Try sample photo"].isEnabled)
      XCTAssertFalse(app.buttons["Stop camera"].exists)
    }
    if !app.buttons["Delete from Models"].isHittable { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
  }
  #endif

  @MainActor
  func testVision() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let download = app.buttons["Download MobileNetV2"]
    if !download.waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    if !download.isHittable { app.swipeUp() }
    download.tap()
    // The form creates the photo controls lazily below the library section.
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 75), app.debugDescription)
    let sample = app.buttons["Try sample photo"]
    if !sample.exists || !sample.isHittable { app.swipeUp() }
    XCTAssertTrue(sample.waitForExistence(timeout: 8), app.debugDescription)
    sample.tap()
    let labels = app.staticTexts["photoLabels"]
    if !labels.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(labels.waitForExistence(timeout: 30), app.debugDescription)
    let prediction = labels.label
    if !app.buttons["Delete from Models"].isHittable { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
    XCTAssertTrue(prediction.contains("cat") || prediction.contains("tabby"), prediction)
  }
}

extension PlaygroundUITests {
  #if DEBUG && targetEnvironment(simulator)
  @MainActor
  func testStreamSpeech() throws {
    let app = XCUIApplication()
    app.launchEnvironment["NXRT_TEST_MIC_DENIED"] = "1"
    app.launch()
    app.tabBars.buttons["Models"].tap()
    func tap(_ name: String) {
      let button = app.buttons[name]
      if !button.exists || !button.isHittable { app.swipeUp() }
      XCTAssertTrue(button.waitForExistence(timeout: 5), app.debugDescription)
      button.tap()
    }
    if !app.buttons["Download NeMo"].waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    tap("Download NeMo")
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 90), app.debugDescription)
    tap("Start microphone")
    let error = app.staticTexts["speechError"]
    if !error.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(error.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertTrue(error.label.contains("Microphone access denied"), error.label)
    XCTAssertTrue(app.buttons["Choose WAV"].isEnabled)
    tap("Stream sample")
    let finish = app.buttons["Finish utterance"]
    XCTAssertTrue(finish.waitForExistence(timeout: 12))
    XCUIDevice.shared.press(.home)
    XCTAssertTrue(app.wait(for: .runningBackground, timeout: 8))
    app.activate()
    XCTAssertTrue(app.buttons["Stream sample"].waitForExistence(timeout: 8))
    XCTAssertFalse(app.staticTexts["speechDraft"].exists)
    XCTAssertFalse(app.staticTexts["transcript"].exists)
    tap("Stream sample")
    XCTAssertTrue(finish.waitForExistence(timeout: 12))
    finish.tap()
    let final = app.staticTexts["speechFinal"]
    if !final.waitForExistence(timeout: 4) { app.swipeUp() }
    XCTAssertTrue(final.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertFalse(final.label.contains("2040 ms"), final.label)
    tap("Stream sample")
    let text = app.staticTexts["transcript"]
    if !text.waitForExistence(timeout: 6) { app.swipeUp() }
    XCTAssertTrue(text.waitForExistence(timeout: 15), app.debugDescription)
    XCTAssertEqual(text.label, "where is my brother now")
    if !final.exists { app.swipeUp() }
    XCTAssertTrue(final.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertTrue(final.label.contains("2040 ms"), final.label)
    XCTAssertFalse(final.label.contains("Drafts 0"), final.label)
    XCTAssertFalse(app.staticTexts["speechDraft"].exists)
    if !app.buttons["Delete from Models"].isHittable { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
  }
  #endif

  @MainActor
  func testSpeech() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let download = app.buttons["Download NeMo"]
    if !download.waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    if !download.isHittable { app.swipeUp() }
    download.tap()
    #if TEST_HUB_RECOVERY
    // check-recovery.py terminates the app after observing a real partial.
    guard app.wait(for: .notRunning, timeout: 60) else { return XCTFail("Missed interruption") }
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let resume = app.buttons["Resume download"]
    XCTAssertTrue(resume.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertFalse(app.buttons["Inspect model"].exists)
    resume.tap()
    #endif
    let sample = app.buttons["Transcribe sample"]
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 90), app.debugDescription)
    if !sample.exists { app.swipeUp() }
    XCTAssertTrue(sample.waitForExistence(timeout: 10), app.debugDescription)
    #if TEST_HUB_RECOVERY
    app.terminate()
    app.launchEnvironment["NXRT_RECOVERY_OFFLINE"] = "1"
    app.launch()
    app.tabBars.buttons["Models"].tap()
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 10), app.debugDescription)
    if !sample.exists { app.swipeUp() }
    XCTAssertTrue(sample.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertFalse(resume.exists)
    #endif
    if !sample.isHittable { app.swipeUp() }
    sample.tap()
    let transcript = app.staticTexts["transcript"]
    if !transcript.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(transcript.waitForExistence(timeout: 45), app.debugDescription)
    let text = transcript.label
    let timing = app.staticTexts["speechTiming"]
    if !timing.exists { app.swipeUp() }
    XCTAssertTrue(timing.waitForExistence(timeout: 5))
    XCTAssertTrue(timing.label.contains("Audio 2040 ms"))
    XCTAssertTrue(timing.label.contains("RTF"))
    if !app.buttons["Delete from Models"].isHittable { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
    XCTAssertEqual(text, "where is my brother now")
  }
}

extension PlaygroundUITests {
  @MainActor
  func testMediaInputs() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    if !app.buttons["Check Hub file"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
      return XCTFail(app.debugDescription)
    }
    func tap(_ name: String, upward: Bool = true) throws {
      let button = app.buttons[name]
      for _ in 0..<10 {
        if button.exists && button.isEnabled && button.isHittable {
          button.tap()
          return
        }
        if upward { app.swipeUp(velocity: .slow) } else { app.swipeDown(velocity: .slow) }
      }
      throw NSError(domain: "PlaygroundUITests", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "Could not reach " + name + " after scrolling. " + app.debugDescription])
    }
    func run(_ graph: String, sample: String, shape: String, output: String) throws {
      try tap(graph)
      try tap("Inspect model")
      try tap("Use media input")
      try tap(sample)
      XCTAssertTrue(app.staticTexts["Media attached · " + shape].waitForExistence(timeout: 5), app.debugDescription)
      try tap("Run locally")
      let result = app.staticTexts["modelResult"]
      if !result.waitForExistence(timeout: 2) { app.swipeUp() }
      XCTAssertTrue(result.waitForExistence(timeout: 10), app.debugDescription)
      XCTAssertTrue(result.label.contains(output), result.label)
      try tap("Remove media", upward: false)
      XCTAssertFalse(result.exists)
      try tap("Delete from Models", upward: false)
      XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 5))
    }
    try run("Add RGB preprocessing", sample: "Attach sample photo", shape: "[1, 224, 224, 3]",
            output: "input · [1, 3, 224, 224] · 602112 bytes")
    try run("Add speech features", sample: "Attach sample WAV", shape: "[1, 32640]",
            output: "audio_signal · [1, 80,")
  }

  @MainActor
  func testStoryInputs() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    if !app.buttons["Check Hub file"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
      return XCTFail(app.debugDescription)
    }
    func tap(_ title: String, afterDownload: Bool = false) throws {
      let button = app.buttons[title]
      if afterDownload {
        XCTAssertTrue(app.buttons["Add model"].waitForExistence(timeout: 90), app.debugDescription)
      }
      for _ in 0..<6 {
        if button.waitForExistence(timeout: 1), button.isHittable { break }
        if button.exists && button.frame.minY < app.frame.minY + 80 { app.swipeDown() }
        else { app.swipeUp() }
      }
      guard button.isHittable else { return XCTFail("Could not reach \(title). " + app.debugDescription) }
      button.tap()
    }
    func generate(_ prompt: String) throws {
      let field = app.textFields["Story prompt"]
      XCTAssertTrue(field.waitForExistence(timeout: 5), app.debugDescription)
      XCTAssertEqual(field.value as? String, prompt)
      XCTAssertFalse(app.staticTexts["story"].exists)
      try tap("Generate story")
      let timing = app.staticTexts["storyTiming"]
      if !timing.waitForExistence(timeout: 3) { app.swipeUp() }
      XCTAssertTrue(timing.waitForExistence(timeout: 45), app.debugDescription)
      let text = app.staticTexts["story"].label
      XCTAssertTrue(text.hasPrefix(prompt) && text.count > prompt.count)
    }
    try tap("Download TinyStories")
    try tap("Add model", afterDownload: true)
    try tap("Download MobileNetV2")
    try tap("Try sample photo", afterDownload: true)
    let labels = app.staticTexts["photoLabels"]
    if !labels.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(labels.waitForExistence(timeout: 40), app.debugDescription)
    let subject = try XCTUnwrap(labels.label.components(separatedBy: " ·").first)
    try tap("Use top label in story")
    try generate("Once upon a time, there was a \(subject)")
    app.swipeDown()
    try tap("Add model")
    try tap("Download NeMo")
    try tap("Transcribe sample", afterDownload: true)
    let transcript = app.staticTexts["transcript"]
    if !transcript.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(transcript.waitForExistence(timeout: 45), app.debugDescription)
    try tap("Use transcript in story")
    try generate("where is my brother now")
    for count in (1...3).reversed() {
      XCTAssertTrue(app.buttons["Library (\(count))"].waitForExistence(timeout: 5))
      try tap("Delete from Models")
    }
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 5))
  }

  @MainActor
  func testStoryCompanions() throws {
    let app = XCUIApplication()
    app.launchArguments += ["-initialHubLink", "https://huggingface.co/onnx-community/TinyStories-1M-ONNX/blob/b873615e9ceb8f2cdb6c14a90641c99052fa4a7f/onnx/model_quantized.onnx"]
    app.launch()
    app.tabBars.buttons["Models"].tap()
    guard app.buttons["Check Hub file"].waitForExistence(timeout: 8) else {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Use an empty library.")
      return XCTFail(app.debugDescription)
    }
    app.buttons["Check Hub file"].tap()
    try reviewHubFile(app).tap()
    XCTAssertTrue(app.buttons["Library (1)"].waitForExistence(timeout: 60), app.debugDescription)
    XCTAssertFalse(app.staticTexts["storyCapacity"].exists)
    app.tabBars.buttons["Explore"].tap()
    let story = app.buttons["Write a story"]
    if !story.isHittable { app.swipeUp() }
    story.tap()
    let download = app.buttons["Download TinyStories"]
    XCTAssertTrue(download.waitForExistence(timeout: 8), app.debugDescription)
    download.tap()
    let generate = app.buttons["Generate story"]
    XCTAssertTrue(generate.waitForExistence(timeout: 90), app.debugDescription)
    generate.tap()
    let result = app.staticTexts["story"]
    XCTAssertTrue(result.waitForExistence(timeout: 45), app.debugDescription)
    XCTAssertTrue(result.label.hasPrefix("Once upon a time, there was a little girl"))
    app.tabBars.buttons["Models"].tap()
    guard app.buttons["Library (2)"].waitForExistence(timeout: 8) else { return XCTFail(app.debugDescription) }
    app.buttons["Library (2)"].tap()
    let complete = app.buttons.matching(NSPredicate(format: "label CONTAINS %@", "2 files · 16002498 bytes")).firstMatch
    XCTAssertTrue(complete.waitForExistence(timeout: 5), app.debugDescription)
    complete.tap()
    XCTAssertTrue(app.staticTexts["storyCapacity"].waitForExistence(timeout: 8))
    let remove = app.buttons["Delete from Models"]
    if !remove.isHittable { app.swipeUp() }
    remove.tap()
    XCTAssertTrue(app.buttons["Library (1)"].waitForExistence(timeout: 8))
    XCTAssertFalse(app.staticTexts["storyCapacity"].exists)
    XCTAssertTrue(remove.waitForExistence(timeout: 8))
    remove.tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
  }

  @MainActor
  func testStories() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let download = app.buttons["Download TinyStories"]
    if !download.waitForExistence(timeout: 4) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    for _ in 0..<6 where !download.exists || !download.isHittable { app.swipeUp() }
    download.tap()
    let sample = app.buttons["Generate story"]
    XCTAssertTrue(sample.waitForExistence(timeout: 90), app.debugDescription)
    let inspect = app.buttons["Inspect model"]
    for _ in 0..<4 where !inspect.exists || !inspect.isHittable { app.swipeUp() }
    inspect.tap()
    if !sample.isHittable { app.swipeDown() }
    let capacity = app.staticTexts["storyCapacity"]
    XCTAssertTrue(capacity.waitForExistence(timeout: 10))
    XCTAssertTrue(capacity.label.contains("Story limit · 95 rows"), capacity.label)
    if !sample.isHittable { app.swipeUp() }
    sample.tap()
    let story = app.staticTexts["story"]
    XCTAssertTrue(story.waitForExistence(timeout: 45), app.debugDescription)
    let ready = NSPredicate(format: "enabled == true")
    let done = XCTNSPredicateExpectation(predicate: ready, object: sample)
    XCTAssertEqual(XCTWaiter.wait(for: [done], timeout: 45), .completed)
    XCTAssertTrue(story.label.hasPrefix("Once upon a time, there was a little girl"), story.label)
    let stats = app.staticTexts["storyTiming"]
    if !stats.exists { app.swipeUp() }
    XCTAssertTrue(stats.waitForExistence(timeout: 5))
    XCTAssertTrue(stats.label.contains("Prefill run"))
    XCTAssertTrue(stats.label.contains("Logical feedback · 35 rows · 143360 B"), stats.label)
    XCTAssertTrue(stats.label.contains("Token gap median"))
    let picker = app.buttons["storyInterface"]
    for _ in 0..<4 where !picker.exists || !picker.isHittable { app.swipeDown() }
    picker.tap()
    app.buttons["sample"].tap()
    XCTAssertTrue(stats.waitForNonExistence(timeout: 5))
    XCTAssertFalse(story.exists)
    for _ in 0..<4 where !sample.exists || !sample.isHittable { app.swipeUp() }
    sample.tap()
    XCTAssertTrue(stats.waitForExistence(timeout: 45))
    XCTAssertTrue(story.exists)
    let remove = app.buttons["Delete from Models"]
    for _ in 0..<6 where !remove.exists || !remove.isHittable { app.swipeUp() }
    remove.tap()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 8))
  }
}

extension PlaygroundUITests {
  @MainActor
  func testMemoryWarning() {
    let app = XCUIApplication()
    app.launchArguments += ["-testMemoryWarning"]
    app.launch()
    app.tabBars.buttons["State Lab"].tap()
    XCTAssertTrue(app.staticTexts["Step 0 · 3"].waitForExistence(timeout: 8))
    app.buttons["Add 2"].tap()
    XCTAssertTrue(app.staticTexts["Step 1 · 5"].waitForExistence(timeout: 8))
    app.buttons["Save branch"].tap()
    XCTAssertTrue(app.staticTexts["Saved · Step 1 · 5"].waitForExistence(timeout: 8))
    for _ in 0..<2 {
      app.buttons["Simulate memory warning"].tap()
      XCTAssertTrue(app.staticTexts["Inference paused"].waitForExistence(timeout: 8))
      XCUIDevice.shared.press(.home)
      XCTAssertTrue(app.wait(for: .runningBackground, timeout: 8))
      app.activate()
      XCTAssertTrue(app.staticTexts["Inference paused"].waitForExistence(timeout: 8))
      XCTAssertFalse(app.tabBars.buttons["State Lab"].exists)
      app.buttons["Start fresh"].tap()
      app.tabBars.buttons["State Lab"].tap()
      XCTAssertTrue(app.staticTexts["Step 0 · 3"].waitForExistence(timeout: 8))
      XCTAssertFalse(app.buttons["Restore branch"].isEnabled)
      app.buttons["Subtract 1"].tap()
      XCTAssertTrue(app.staticTexts["Step 1 · 2"].waitForExistence(timeout: 8))
    }
  }
}

extension PlaygroundUITests {
  @MainActor
  func testSearchHub() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let search = app.segmentedControls.buttons["Search"]
    if !search.waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve installed models.")
      return XCTFail(app.debugDescription)
    }
    search.tap()
    for title in ["Search Hugging Face", "onnxmodelzoo/mnist-12", "mnist-12.onnx"] {
      let button = app.buttons[title]
      if title == "mnist-12.onnx", !button.waitForExistence(timeout: 2) { app.swipeUp() }
      guard button.waitForExistence(timeout: 20) else { return XCTFail(app.debugDescription) }
      if !button.isHittable { app.swipeUp() }
      if title == "mnist-12.onnx" {
        XCTAssertTrue((button.value as? String)?.contains("Estimated storage fit") == true)
      }
      button.tap()
    }
    let estimate = app.staticTexts["installEstimate"]
    if !estimate.waitForExistence(timeout: 3) { app.swipeUp(velocity: .slow) }
    guard estimate.waitForExistence(timeout: 8) else { return XCTFail(app.debugDescription) }
    XCTAssertTrue(estimate.label.contains("Fresh install peak · 52286 B"), estimate.label)
    _ = try reviewHubFile(app)
    XCTAssertFalse(app.buttons["Inspect model"].exists)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testExternalWeights() throws {
    let app = XCUIApplication()
    app.launchArguments += ["-initialHubLink", "https://huggingface.co/wenyun/cnn-mnist-digit-recognition/blob/70e94ef5c4153fc0490cb0d424c35c435b46a65c/model.onnx"]
    app.launch()
    app.tabBars.buttons["Models"].tap()
    func tap(_ label: String) {
      let button = app.buttons[label]
      XCTAssertTrue(button.waitForExistence(timeout: 30), app.debugDescription)
      if !button.isHittable { app.swipeUp() }
      button.tap()
    }
    if !app.buttons["Check Hub file"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installations.")
      return XCTFail(app.debugDescription)
    }
    tap("Check Hub file")
    try reviewHubFile(app).tap()
    tap("Inspect model")
    XCTAssertTrue(app.staticTexts["External weights required · 9 tensors"].waitForExistence(timeout: 10), app.debugDescription)
    if !app.buttons["Check Hub weights"].exists { app.swipeUp() }
    tap("Check Hub weights")
    XCTAssertTrue(app.staticTexts["model.onnx.data · \(696960.formatted()) bytes"].waitForExistence(timeout: 30), app.debugDescription)
    tap("Install weights")
    XCTAssertTrue(app.staticTexts["External weights installed"].waitForExistence(timeout: 30), app.debugDescription)
    app.terminate()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    tap("Inspect model")
    XCTAssertTrue(app.staticTexts["External weights verified"].waitForExistence(timeout: 10), app.debugDescription)
    app.swipeUp()
    tap("Run locally")
    let output = app.staticTexts["modelResult"]
    if !output.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(output.waitForExistence(timeout: 15), app.debugDescription)
    XCTAssertTrue(output.label.contains("logits · [1, 10] · 40 bytes"))
    app.swipeDown()
    if !app.buttons["Delete from Models"].exists { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPhotoChat() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Photo chat fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the photo chat fixture first.")
    app.buttons["Inspect model"].tap()
    let attach = app.buttons["Use sample photo"]
    if !attach.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(attach.waitForExistence(timeout: 5))
    attach.tap()
    let reset = app.buttons["Clear conversation"]
    if !reset.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(reset.waitForExistence(timeout: 5))
    for turn in 0...1 {
      let input = app.textFields["generationInput"]
      if !input.isHittable { app.swipeUp() }
      input.tap()
      input.typeText(turn == 0 ? "color" : "again")
      let generate = app.buttons["Generate up to 128 tokens"]
      if !generate.isHittable { app.swipeUp() }
      generate.tap()
      let answer = app.staticTexts[turn == 0 ? "turn-1" : "turn-3"]
      if !answer.waitForExistence(timeout: 2) { app.swipeDown() }
      XCTAssertTrue(answer.waitForExistence(timeout: 5))
      XCTAssertEqual(answer.label, "red")
    }
    for _ in 0..<5 where !reset.isHittable { app.swipeDown() }
    reset.tap()
    XCTAssertFalse(app.staticTexts["turn-1"].exists)
    XCTAssertTrue(app.buttons["Attach photo"].waitForExistence(timeout: 5))
    XCTAssertFalse(reset.exists)
  }

  @MainActor
  func testPackagedGeneration() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    if !app.buttons["Add bundled ReLU"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installations.")
      return XCTFail(app.debugDescription)
    }
    let add = app.buttons["Add text generation example"]
    for _ in 0..<6 where !add.exists || !add.isHittable { app.swipeUp() }
    add.tap()
    let inspect = app.buttons["Inspect model"]
    XCTAssertTrue(inspect.waitForExistence(timeout: 5))
    XCTAssertFalse(app.buttons["Generate up to 128 tokens"].exists)
    inspect.tap()
    let generate = app.buttons["Generate up to 128 tokens"]
    if !generate.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(generate.waitForExistence(timeout: 5))
    let chat = app.switches["Use chat template"]
    XCTAssertEqual(chat.value as? String, "1")
    for run in 0..<3 {
      if run == 1 {
        // Leave an unsent draft alongside the completed turn.
        let draft = app.textFields["generationInput"]
        for _ in 0..<4 where !draft.isHittable { app.swipeDown() }
        draft.tap()
        draft.typeText("unsent")
        XCTAssertEqual(draft.value as? String, "unsent")
        app.terminate()
        XCTAssertTrue(app.wait(for: .notRunning, timeout: 8))
        app.launch()
        app.tabBars.buttons["Models"].tap()
        XCTAssertTrue(inspect.waitForExistence(timeout: 8))
        inspect.tap()
        for _ in 0..<5 where !generate.exists { app.swipeUp() }
        XCTAssertTrue(generate.waitForExistence(timeout: 5))
        XCTAssertFalse(generate.isEnabled)
        XCTAssertEqual(chat.value as? String, "1")
        XCTAssertFalse(app.buttons["Clear conversation"].exists)
        XCTAssertFalse(app.staticTexts["turn-1"].exists)
        XCTAssertFalse(app.staticTexts["packageTiming"].exists)
        XCTAssertFalse(app.staticTexts["Finished · EOS"].exists)
      }
      if run == 2 {
        for _ in 0..<5 where !chat.exists || !chat.isHittable || chat.frame.minY < 100 { app.swipeDown() }
        chat.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
        XCTAssertEqual(chat.value as? String, "0")
      }
      let input = app.textFields["generationInput"]
      if !input.isHittable { app.swipeUp() }
      input.tap()
      input.typeText(run < 2 ? "hello" : "user hello assistant")
      if !generate.isHittable { app.swipeUp() }
      generate.tap()
      let output = app.staticTexts[run < 2 ? "turn-1" : "reply"]
      if !output.waitForExistence(timeout: 2) { app.swipeUp() }
      XCTAssertTrue(output.waitForExistence(timeout: 5))
      XCTAssertEqual(output.label, "reply")
      if run == 2 { XCTAssertFalse(app.buttons["Clear conversation"].exists) }
      let finished = app.staticTexts["Finished · EOS"]
      if !finished.waitForExistence(timeout: 2) { app.swipeUp() }
      XCTAssertTrue(finished.waitForExistence(timeout: 5))
      let stats = app.staticTexts["packageTiming"]
      if !stats.waitForExistence(timeout: 2) { app.swipeUp() }
      XCTAssertTrue(stats.waitForExistence(timeout: 5))
      XCTAssertTrue(stats.label.contains("2 token events"))
      XCTAssertTrue(stats.label.contains("Prefill run"), stats.label)
      XCTAssertTrue(stats.label.contains("Logical feedback · 4 rows · 16 B"), stats.label)
      if !generate.isHittable { app.swipeDown() }
    }
    let remove = app.buttons["Delete from Models"]
    for _ in 0..<6 where !remove.exists || !remove.isHittable { app.swipeDown() }
    remove.tap()
    XCTAssertTrue(app.buttons["Add bundled ReLU"].waitForExistence(timeout: 5))
  }

  @MainActor
  func testPackagedGraph() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    if !app.buttons["Add bundled ReLU"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installations.")
      return XCTFail(app.debugDescription)
    }
    let add = app.buttons["Add bundled .nxrtpackage"]
    for _ in 0..<6 where !add.isHittable { app.swipeUp() }
    XCTAssertTrue(add.waitForExistence(timeout: 5), app.debugDescription)
    add.tap()
    let inspect = app.buttons["Inspect model"]
    XCTAssertTrue(inspect.waitForExistence(timeout: 5), app.debugDescription)
    inspect.tap()
    XCTAssertTrue(app.buttons["Text workflow unavailable"].waitForExistence(timeout: 5))
    XCTAssertFalse(app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Generate up to ")).firstMatch.exists)
    XCTAssertFalse(app.switches["Use chat template"].exists)
    let limit = app.buttons["modelLimit"]
    XCTAssertTrue(limit.label.contains("64 MiB"), limit.label)
    limit.tap()
    app.buttons["256 MiB"].tap()
    XCTAssertTrue(limit.label.contains("256 MiB"), limit.label)
    XCTAssertFalse(app.buttons["Text workflow unavailable"].exists)
    inspect.tap()
    XCTAssertTrue(app.buttons["Text workflow unavailable"].waitForExistence(timeout: 5))
    app.swipeUp()
    XCTAssertTrue(app.staticTexts["Package default graph · weights checked at load"].waitForExistence(timeout: 5))
    let payload = app.staticTexts["tensorPayload"]
    XCTAssertTrue(payload.waitForExistence(timeout: 5))
    XCTAssertTrue(payload.label.contains("inputs 4 B · outputs 4 B"), payload.label)
    #if TEST_DRIFT_METAL
    app.buttons["placement"].tap()
    app.buttons["Require Drift Metal"].tap()
    #endif
    app.buttons["Check placement"].tap()
    let result = app.staticTexts["modelResult"]
    if !result.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(result.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertTrue(result.label.contains("Placement prepared"), result.label)
    XCTAssertTrue(result.label.contains("Execution and peak memory unverified"))
    XCTAssertTrue(result.label.contains("Native load · "), result.label)
    XCTAssertTrue(result.label.contains("Process RSS · before"), result.label)
    XCTAssertFalse(result.label.contains("Y · [1]"))
    app.buttons["Run locally"].tap()
    let inferred = XCTNSPredicateExpectation(predicate: NSPredicate(format: "label CONTAINS %@", "Y · [1]"), object: result)
    XCTAssertEqual(XCTWaiter.wait(for: [inferred], timeout: 10), .completed)
    #if TEST_DRIFT_METAL
    XCTAssertTrue(result.label.contains("Provider · ml_drift"), result.label)
    #else
    XCTAssertTrue(result.label.contains("Provider · "))
    #endif
    XCTAssertTrue(result.label.contains("Y · [1] · 4 bytes\n2.0"))
    let estimate = app.buttons["Estimate activations · 1 run"]
    if !estimate.isHittable { app.swipeUp() }
    estimate.tap()
    let planned = XCTNSPredicateExpectation(
      predicate: NSPredicate(format: "label CONTAINS %@", "Activation estimate · "), object: result)
    XCTAssertEqual(XCTWaiter.wait(for: [planned], timeout: 10), .completed)
    #if TEST_DRIFT_METAL
    XCTAssertTrue(result.label.contains("unavailable for partitioned execution"), result.label)
    XCTAssertTrue(result.label.contains("Provider · ml_drift"), result.label)
    #else
    XCTAssertFalse(result.label.contains("Activation estimate · unavailable"), result.label)
    #endif
    XCTAssertTrue(result.label.contains("Largest post-run RSS"), result.label)
    XCTAssertTrue(result.label.contains("Y · [1] · 4 bytes\n2.0"), result.label)
    XCTAssertFalse(app.staticTexts["runMeasurements"].exists)
    let compare = app.buttons["Compare 5 runs with CPU"]
    if !compare.isHittable { app.swipeUp() }
    compare.tap()
    let timings = app.staticTexts["runMeasurements"]
    if !timings.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(timings.waitForExistence(timeout: 10))
    XCTAssertTrue(timings.label.contains("CPU before · "), timings.label)
    XCTAssertTrue(timings.label.contains("CPU after · "), timings.label)
    XCTAssertTrue(timings.label.contains("CPU warm median"), timings.label)
    XCTAssertTrue(timings.label.contains("Final outputs agree · 4 B"), timings.label)
    #if TEST_DRIFT_METAL
    XCTAssertFalse(timings.label.contains("Replay ·"))
    #else
    XCTAssertTrue(timings.label.contains("Replay · external-zero-v1"), timings.label)
    #endif
    XCTAssertTrue(timings.label.contains("Use Estimate activations for a separate run."), timings.label)
    #if targetEnvironment(simulator)
    XCTAssertTrue(timings.label.contains("Environment simulator"), timings.label)
    #else
    XCTAssertTrue(timings.label.contains("Environment deviceBuild"), timings.label)
    #endif
    XCTAssertTrue(timings.label.contains(" B pages"), timings.label)
    #if targetEnvironment(simulator) && !TEST_DRIFT_METAL
    if !compare.isHittable { app.swipeDown() }
    compare.tap()
    let history = XCTNSPredicateExpectation(
      predicate: NSPredicate(format: "label CONTAINS %@", "Previous comparison · final outputs agreed"), object: result)
    XCTAssertEqual(XCTWaiter.wait(for: [history], timeout: 10), .completed, result.label)
    #endif
    app.swipeDown()
    if !app.buttons["Delete from Models"].isHittable { app.swipeDown() }
    app.buttons["Delete from Models"].tap()
    XCTAssertTrue(add.waitForExistence(timeout: 5) || app.buttons["Add bundled ReLU"].exists)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testMobileNetReplay() throws {
    try catalogExample("Download MobileNetV2") { app, tap in
      try tap("Inspect model", true)
      try tap("Compare 5 runs with CPU", true)
      let timings = app.staticTexts["runMeasurements"]
      if !timings.waitForExistence(timeout: 5) { app.swipeUp() }
      XCTAssertTrue(timings.waitForExistence(timeout: 120), app.debugDescription)
      XCTAssertTrue(timings.label.contains("Replay · mobilenet-zero-v1"), timings.label)
    }
  }

  @MainActor
  func testCohereCaptions() throws {
    try checkCaptions("Download Nano", english: "lamps", finalMetric: "Final ·")
  }

  @MainActor
  func testMultilingualCaptions() throws {
    try checkCaptions("Download Starling", english: "LIGHT", finalMetric: "100 steps")
  }

  @MainActor
  private func checkCaptions(_ download: String, english: String, finalMetric: String) throws {
    try catalogExample(download, ready: "Stream three languages", deleteBelow: true, limit: 1024) { app, tap in
      try tap("Stream three languages", false)
      let captions = app.staticTexts["captions"]
      let partial = XCTNSPredicateExpectation(predicate: NSPredicate(format: "label CONTAINS %@", "研究"), object: captions)
      XCTAssertEqual(XCTWaiter.wait(for: [partial], timeout: 90), .completed)
      XCTAssertTrue(app.buttons["Finish captions"].exists)
      let timing = app.staticTexts["captionTiming"]
      XCTAssertTrue(timing.label.contains("Compute RTF"), timing.label)
      XCTAssertTrue(app.staticTexts["Captions complete"].waitForExistence(timeout: 150))
      XCTAssertTrue(timing.label.contains(finalMetric), timing.label)
      if download == "Download Nano" {
        try tap("Word & token timestamps", true)
        let timeline = app.staticTexts["captionTimeline"]
        XCTAssertTrue(timeline.waitForExistence(timeout: 5), app.debugDescription)
        XCTAssertTrue(timeline.label.contains("lamps") && timeline.label.contains("00:"), timeline.label)
        try tap("Word & token timestamps", false)
      }
      if !captions.exists { app.swipeUp(velocity: .slow) }
      for phrase in ["研究", english, "看板"] { XCTAssertTrue(captions.label.contains(phrase), captions.label) }
      try tap("Stream three languages", false)
      XCTAssertTrue(app.buttons["Finish captions"].waitForExistence(timeout: 90))
      app.buttons["Finish captions"].tap()
      XCTAssertTrue(app.buttons["Finish captions"].waitForNonExistence(timeout: 30))
      // An early finish can still decode the first few hundred milliseconds.
      XCTAssertTrue(app.buttons["Stream three languages"].waitForExistence(timeout: 30))
      XCTAssertFalse(captions.exists && captions.label.contains("看板"))
      if download == "Download Starling" { XCTAssertFalse(timing.exists && timing.label.contains(finalMetric)) }
      XCTAssertTrue(app.staticTexts["No speech detected"].exists || app.staticTexts["Captions complete"].exists)
    }
  }

  @MainActor
  func testSynthesis() throws {
    try catalogExample("Download MMS voice", ready: "Synthesize speech", deleteBelow: true, limit: 256) { app, tap in
      try tap("Synthesize speech", false)
      let summary = app.staticTexts["speechReady"]
      XCTAssertTrue(summary.waitForExistence(timeout: 60), app.debugDescription)
      XCTAssertTrue(summary.label.contains("16 kHz mono"))
      XCTAssertTrue(app.buttons["Play speech"].exists)
    }
  }

  @MainActor
  func testSpokenTicket() throws {
    try catalogExample("Download MobileBERT", ready: "Analyze ticket", deleteBelow: true) { app, tap in
      try tap("Add model", false)
      try tap("Download NeMo", true)
      XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 90))
      if !app.buttons["Transcribe sample"].isHittable { app.swipeUp() }
      XCTAssertFalse(app.buttons["Use transcript as ticket"].exists)
      try tap("Transcribe sample", true)
      if !app.staticTexts["transcript"].waitForExistence(timeout: 3) { app.swipeUp() }
      XCTAssertTrue(app.staticTexts["transcript"].waitForExistence(timeout: 45))
      try tap("Use transcript as ticket", true)
      let ticket = app.descendants(matching: .any)["ticket"]
      XCTAssertTrue(ticket.waitForExistence(timeout: 5))
      XCTAssertEqual(ticket.value as? String, "where is my brother now")
      XCTAssertFalse(app.staticTexts["decision0"].exists)
      try tap("Analyze ticket", true)
      if !app.staticTexts["decision0"].waitForExistence(timeout: 3) { app.swipeUp() }
      XCTAssertTrue(app.staticTexts["decision0"].waitForExistence(timeout: 60))
      try tap("Delete from Models", true)
      XCTAssertTrue(app.buttons["Library (1)"].waitForExistence(timeout: 10))
    }
  }

  @MainActor
  func testDecision() throws {
    try catalogExample("Download MobileBERT", ready: "Analyze ticket", deleteBelow: true) { app, tap in
      for team in ["Billing", "Technical"] {
        try tap("Analyze ticket", false)
        let winner = app.staticTexts["decision0"]
        XCTAssertTrue(winner.waitForExistence(timeout: 60), app.debugDescription)
        XCTAssertEqual(winner.label, "Suggested team · " + team)
        XCTAssertTrue(app.staticTexts["decision2"].exists)
        try tap("Switch example", false)
        XCTAssertTrue(winner.waitForNonExistence(timeout: 5))
      }
    }
  }

  @MainActor
  func testSegmentation() throws {
    try catalogExample("Download U²-Net") { app, tap in
      try tap("Segment sample", true)
      let coverage = app.staticTexts["foreground"]
      if !coverage.waitForExistence(timeout: 5) { app.swipeUp() }
      XCTAssertTrue(coverage.waitForExistence(timeout: 60), app.debugDescription)
      let percent = try XCTUnwrap(Int(coverage.label.filter(\.isNumber)))
      XCTAssertTrue((30...50).contains(percent), coverage.label)
      try tap("Show mask", true)
      XCTAssertTrue(app.images["Mask"].waitForExistence(timeout: 5))
    }
  }

  @MainActor
  func testKolam() throws {
    try catalogExample("Download Kolam Kala") { app, tap in
      for (action, expected, up) in [
        ("Generate pattern", "Seed 1 · 1738 bright pixels", true),
        ("Next pattern", "Seed 2 · 1736 bright pixels", false),
        ("Previous pattern", "Seed 1 · 1738 bright pixels", true)
      ] {
        try tap(action, up)
        let summary = app.staticTexts["patternSummary"]
        let match = NSPredicate(format: "label == %@", expected)
        let check = XCTNSPredicateExpectation(predicate: match, object: summary)
        XCTAssertEqual(XCTWaiter.wait(for: [check], timeout: 15), .completed, app.debugDescription)
      }
    }
  }

  @MainActor
  private func catalogExample(_ download: String, ready: String = "Inspect model", deleteBelow: Bool = false, limit: Int? = nil,
                              check: (XCUIApplication, (String, Bool) throws -> Void) throws -> Void) throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    func tap(_ label: String, up: Bool = true) throws {
      let button = app.buttons[label]
      for _ in 0..<10 {
        if button.exists && button.isHittable { button.tap(); return }
        if up { app.swipeUp(velocity: .slow) } else { app.swipeDown(velocity: .slow) }
      }
      XCTFail("Missing " + label + app.debugDescription)
    }
    if !app.buttons["Check Hub file"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installs.")
    }
    if let limit {
      app.buttons["modelLimit"].tap()
      app.buttons["\(limit) MiB"].tap()
    }
    try tap(download)
    XCTAssertTrue(app.buttons[ready].waitForExistence(timeout: limit == nil ? 90 : 300), app.debugDescription)
    try check(app, tap)
    if deleteBelow { app.swipeUp(velocity: .slow) } else { app.swipeDown(velocity: .slow) }
    try tap("Delete from Models", up: deleteBelow)
    XCTAssertTrue(app.buttons["Delete from Models"].waitForNonExistence(timeout: 10), app.debugDescription)
    app.swipeDown()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 10), app.debugDescription)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testTensorWorkflow() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    if !app.buttons["Add bundled ReLU"].waitForExistence(timeout: 5) {
      try XCTSkipIf(app.buttons["Inspect model"].exists, "Preserve existing installations.")
      return XCTFail(app.debugDescription)
    }
    func tap(_ label: String, up: Bool = true) throws {
      let button = app.buttons[label]
      for _ in 0..<7 {
        if button.exists && button.isEnabled && button.isHittable { button.tap(); return }
        if up { app.swipeUp(velocity: .slow) } else { app.swipeDown(velocity: .slow) }
      }
      throw NSError(domain: "PlaygroundUITests", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing " + label])
    }
    try tap("Add text generation example")
    XCTAssertTrue(app.buttons["Inspect model"].waitForExistence(timeout: 5))
    app.buttons["Inspect model"].tap()
    let details = "Text workflow declared · execution untested"
    try tap(details)
    let report = app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@ AND label CONTAINS %@",
      "Planned · cpu_ep · cpu:0 · execution untested", "Declared I/O ·")).firstMatch
    XCTAssertTrue(report.waitForExistence(timeout: 5))
    try tap(details, up: false)
    let label = "Tensor workflow · step · nxrt.tensor"
    XCTAssertTrue(app.buttons[label].waitForExistence(timeout: 6), app.debugDescription)
    try tap(label)
    try tap("Run tensor workflow")
    let result = app.staticTexts["workflowResult"]
    XCTAssertTrue(result.waitForExistence(timeout: 8), app.debugDescription)
    XCTAssertTrue(result.label.contains("history [1, 2, 1]"))
    XCTAssertTrue(result.label.contains("logits [1, 1, 6]"))
    XCTAssertTrue(result.label.contains("Actual tensors · inputs 12 B · outputs 32 B"), result.label)
    XCTAssertFalse(result.label.contains("Process RSS"))
    let payload = app.staticTexts["workflowPayload"]
    XCTAssertTrue(payload.label.contains("inputs 12 B · outputs unknown"), payload.label)
    let history = app.switches["workflowOutput.history"].firstMatch
    let logits = app.switches["workflowOutput.logits"].firstMatch
    let control = CGVector(dx: 0.92, dy: 0.5)
    history.coordinate(withNormalizedOffset: control).tap()
    XCTAssertTrue(result.waitForNonExistence(timeout: 3))
    XCTAssertTrue(payload.label.contains("inputs 12 B · outputs 24 B"), payload.label)
    logits.coordinate(withNormalizedOffset: control).tap()
    XCTAssertFalse(app.buttons["Run tensor workflow"].isEnabled)
    logits.coordinate(withNormalizedOffset: control).tap()
    try tap("Run with memory checks")
    XCTAssertTrue(result.waitForExistence(timeout: 8))
    XCTAssertTrue(result.label.contains("Actual tensors · inputs 12 B · outputs 24 B"), result.label)
    XCTAssertTrue(result.label.contains("Process RSS · before "), result.label)
    XCTAssertTrue(result.label.contains(" · closed "), result.label)
    XCTAssertTrue(result.label.contains("Physical footprint"), result.label)
    XCTAssertTrue(result.label.contains("Process lifetime peak RSS"), result.label)
    XCTAssertTrue(result.label.contains("logits [1, 1, 6]"))
    XCTAssertFalse(result.label.contains("history ["))
    app.swipeDown()
    try tap("Delete from Models", up: false)
    XCTAssertTrue(app.buttons["Delete from Models"].waitForNonExistence(timeout: 8))
    app.swipeDown()
    XCTAssertTrue(app.buttons["Check Hub file"].waitForExistence(timeout: 5), app.debugDescription)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPackagePhoto() throws { try checkPackagePhoto("photo") }

  @MainActor
  func testPackageClassIDs() throws { try checkPackagePhoto("unlabeled") }

  @MainActor
  private func checkPackagePhoto(_ entry: String) throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Vision fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the vision UI fixture first.")
    func tap(_ name: String) {
      let button = app.buttons[name]
      for _ in 0..<6 {
        if button.exists && button.isHittable && button.isEnabled { button.tap(); return }
        app.swipeUp(velocity: .slow)
      }
      XCTFail("Missing " + name)
    }
    tap("Inspect model")
    tap("Photo workflow · \(entry) · pkg.nxrt.classification")
    XCTAssertFalse(app.buttons["Photo workflow · tensor_only · pkg.nxrt.classification"].exists)
    tap("Try sample photo")
    let prediction = app.staticTexts["photoLabels"]
    XCTAssertTrue(prediction.waitForExistence(timeout: 10))
    if entry == "unlabeled" {
      XCTAssertTrue(prediction.label.hasPrefix("Class "), prediction.label)
      XCTAssertTrue(app.staticTexts["This model provides class IDs without labels."].exists)
      XCTAssertFalse(app.buttons["Use top label in story"].exists)
      XCTAssertFalse(app.buttons["Keep text for another tool"].exists)
    } else {
      XCTAssertTrue(app.buttons["Keep text for another tool"].waitForExistence(timeout: 5))
      XCTAssertTrue(prediction.label.contains("cat") || prediction.label.contains("tabby"), prediction.label)
    }
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPackageSynthesis() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Voice fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the voice UI fixture first.")
    app.buttons["modelLimit"].tap()
    app.buttons["256 MiB"].tap()
    app.buttons["Inspect model"].tap()
    // The general Models list also contains tensor workflows above the voice.
    XCTAssertTrue(app.buttons["Package details"].waitForExistence(timeout: 10), app.debugDescription)
    if !app.buttons["Speech synthesis · narrate"].isHittable { app.swipeUp() }
    try runVoice(app)
  }

  @MainActor
  private func exploreLargePackage(_ scenario: String, title: String, limit: Int, in current: XCUIApplication? = nil) throws -> XCUIApplication {
    continueAfterFailure = false
    let app = current ?? XCUIApplication()
    if current == nil { app.launch() }
    let task = app.buttons[scenario]
    if !task.isHittable { app.swipeUp() }
    task.tap()
    let menu = app.buttons["Use installed package"]
    try XCTSkipUnless(menu.waitForExistence(timeout: 5), "Stage the large package fixture first.")
    menu.tap()
    let item = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", title)).firstMatch
    try XCTSkipUnless(item.waitForExistence(timeout: 5), "Stage the \(title) fixture first.")
    item.tap()
    XCTAssertTrue(app.buttons["Inspect with 64 MiB limit"].waitForExistence(timeout: 5))
    XCTAssertFalse(app.buttons["Package details"].exists)
    let action = app.buttons["Inspect with \(limit.formatted()) MiB limit"]
    XCTAssertTrue(action.isEnabled)
    action.tap()
    XCTAssertTrue(app.buttons["Package details"].waitForExistence(timeout: 10), app.debugDescription)
    return app
  }

  @MainActor
  func testExploreSynthesis() throws {
    let app = try exploreLargePackage("Text to speech", title: "00 Voice fixture", limit: 256)
    try runVoice(app)
  }

  @MainActor
  private func runVoice(_ app: XCUIApplication) throws {
    let voice = app.buttons["Speech synthesis · narrate"]
    XCTAssertTrue(voice.waitForExistence(timeout: 10), app.debugDescription)
    voice.tap()
    let input = app.textFields["synthesisInput"]
    XCTAssertTrue(input.waitForExistence(timeout: 5))
    let run = app.buttons["Synthesize speech"]
    if !run.exists { app.swipeUp() }
    XCTAssertFalse(run.isEnabled)
    input.tap()
    input.typeText("Hello world")
    XCTAssertTrue(app.staticTexts["synthesisLimit"].label.contains("11 / 24 UTF-8 bytes"))
    run.tap()
    let status = app.staticTexts["speechReady"]
    XCTAssertTrue(status.waitForExistence(timeout: 45), app.debugDescription)
    XCTAssertTrue(status.label.contains("16 kHz mono"))
    XCTAssertTrue(app.buttons["Play speech"].exists)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testMultipleGenerationViews() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Multiple views")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the multiple generation views fixture first.")
    app.buttons["Inspect model"].tap()
    try runCompletion(app)
  }

  @MainActor
  func testTransferTextBetweenPackages() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    let story = app.buttons["Write a story"]
    if !story.isHittable { app.swipeUp() }
    story.tap()
    let menu = app.buttons["Use installed package"]
    try XCTSkipUnless(menu.waitForExistence(timeout: 6), "Stage the text and voice packages.")
    menu.tap()
    let item = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Multiple views")).firstMatch
    try XCTSkipUnless(item.waitForExistence(timeout: 5), "Stage the multiple generation views fixture.")
    item.tap()
    try runCompletion(app)
    let keep = app.buttons["Keep text for another tool"]
    if !keep.isHittable { app.swipeDown() }
    XCTAssertTrue(keep.waitForExistence(timeout: 5), app.debugDescription)
    keep.tap()
    let discard = app.buttons["Discard text"]
    XCTAssertTrue(discard.waitForExistence(timeout: 5))
    discard.tap()
    XCTAssertTrue(keep.waitForExistence(timeout: 5))
    keep.tap()
    XCTAssertTrue(discard.waitForExistence(timeout: 5))
    app.navigationBars.buttons.firstMatch.tap()
    XCTAssertTrue(app.staticTexts["Choose a scenario"].waitForExistence(timeout: 5), app.debugDescription)
    _ = try exploreLargePackage("Text to speech", title: "00 Voice fixture", limit: 256, in: app)
    let voice = app.buttons["Speech synthesis · narrate"]
    XCTAssertTrue(voice.waitForExistence(timeout: 10), app.debugDescription)
    voice.tap()
    let insert = app.buttons["Use kept text as speech input"]
    XCTAssertTrue(insert.waitForExistence(timeout: 5), app.debugDescription)
    insert.tap()
    XCTAssertEqual(app.textFields["synthesisInput"].value as? String, "reply")
    XCTAssertFalse(discard.exists)
    XCTAssertFalse(app.staticTexts["speechReady"].exists)
    let run = app.buttons["Synthesize speech"]
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let status = app.staticTexts["speechReady"]
    XCTAssertTrue(status.waitForExistence(timeout: 45), app.debugDescription)
    XCTAssertTrue(status.label.contains("16 kHz mono"))
  }

  @MainActor
  func testExplorePackage() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    func choosePackage() throws {
      let menu = app.buttons["Use installed package"]
      try XCTSkipUnless(menu.waitForExistence(timeout: 6), "Stage the multiple generation views fixture first.")
      menu.tap()
      let item = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Multiple views")).firstMatch
      XCTAssertTrue(item.waitForExistence(timeout: 5), app.debugDescription)
      item.tap()
    }
    app.buttons["Generate art"].tap()
    try choosePackage()
    let mismatch = app.staticTexts["No matching workflow for this scenario. Choose another package or use the example."]
    XCTAssertTrue(mismatch.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertFalse(app.textFields["generationInput"].exists)
    app.buttons["Use example"].tap()
    XCTAssertTrue(app.buttons["Download Kolam Kala"].waitForExistence(timeout: 5) || app.buttons["Generate pattern"].exists)
    app.navigationBars.buttons.firstMatch.tap()
    let story = app.buttons["Write a story"]
    if !story.isHittable { app.swipeUp() }
    story.tap()
    try choosePackage()
    try runCompletion(app)
    let keep = app.buttons["Keep text for another tool"]
    if !keep.isHittable { app.swipeDown() }
    keep.tap()
    let discard = app.buttons["Discard text"]
    XCTAssertTrue(discard.waitForExistence(timeout: 5))
    XCUIDevice.shared.press(.home)
    XCTAssertTrue(app.wait(for: .runningBackground, timeout: 8))
    app.activate()
    XCTAssertFalse(discard.exists)
    XCTAssertFalse(app.buttons["Use kept text as message"].exists)
  }

  @MainActor
  private func runCompletion(_ app: XCUIApplication) throws {
    let limit = app.buttons["Output limit · 6 tokens"]
    if !limit.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(limit.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertFalse(app.buttons["Generate up to 6 tokens"].isEnabled)
    limit.tap()
    app.buttons["2"].tap()
    let input = app.textFields.matching(identifier: "generationInput").firstMatch
    input.tap()
    input.typeText("user hello assistant")
    let run = app.buttons["Generate up to 2 tokens"]
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let output = app.staticTexts["reply"]
    if !output.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(output.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertTrue(app.staticTexts["Finished · EOS"].exists)
    let chat = app.switches["Use chat template"]
    if !chat.exists { app.swipeUp() }
    XCTAssertEqual(chat.value as? String, "1")
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPackageEntailment() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Claim fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the claim fixture first.")
    app.buttons["Inspect model"].tap()
    let panel = app.buttons["Text entailment · verify"]
    XCTAssertTrue(panel.waitForExistence(timeout: 10), app.debugDescription)
    panel.tap()
    let input = app.textFields["claimPremise"]
    XCTAssertTrue(input.waitForExistence(timeout: 5))
    if !app.buttons["Check claim"].exists { app.swipeUp() }
    XCTAssertFalse(app.buttons["Check claim"].isEnabled)
    XCTAssertTrue(app.staticTexts["claimLimits"].label.contains("64 UTF-8 bytes per text · 48 tokens"))
    input.tap()
    input.typeText("The dog is asleep.")
    let claims = app.descendants(matching: .any)["claimCandidates"]
    claims.tap()
    claims.typeText("The dog is sleeping.")
    let check = app.buttons["Check claim"]
    if !check.isHittable { app.swipeUp() }
    check.tap()
    let result = app.staticTexts["claimResult"]
    XCTAssertTrue(result.waitForExistence(timeout: 30), app.debugDescription)
    XCTAssertTrue(result.label.contains("Contradicts"))
    claims.tap()
    claims.typeText("\nThe dog is awake.")
    let rank = app.buttons["Rank claims"]
    XCTAssertTrue(rank.waitForExistence(timeout: 4))
    if !rank.isHittable { app.swipeUp() }
    rank.tap()
    XCTAssertTrue(result.waitForExistence(timeout: 30), app.debugDescription)
    XCTAssertTrue(result.label.split(separator: "\n").first?.contains("sleeping") == true, result.label)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPackageSampling() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Seed fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the sampler fixture first.")
    app.buttons["Inspect model"].tap()
    runSampler(app)
  }

  @MainActor
  func testExploreSampling() throws {
    continueAfterFailure = false
    let app = XCUIApplication()
    app.launch()
    app.buttons["Generate art"].tap()
    let menu = app.buttons["Use installed package"]
    try XCTSkipUnless(menu.waitForExistence(timeout: 5), "Stage the sampler fixture first.")
    menu.tap()
    let item = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Seed fixture")).firstMatch
    try XCTSkipUnless(item.waitForExistence(timeout: 5), "Stage the sampler fixture first.")
    item.tap()
    runSampler(app)
  }

  @MainActor
  private func runSampler(_ app: XCUIApplication) {
    let panel = app.buttons["Seeded sampling · draw"]
    XCTAssertTrue(panel.waitForExistence(timeout: 10), app.debugDescription)
    panel.tap()
    let run = app.buttons["Run sampler"]
    if !run.waitForExistence(timeout: 2) { app.swipeUp() }
    run.tap()
    let preview = app.staticTexts["samplePreview"]
    if !preview.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(preview.waitForExistence(timeout: 10), app.debugDescription)
    let first = preview.label
    XCTAssertTrue(first.contains("Seed 1 · [1, 64, 64]"))
    XCTAssertFalse(app.staticTexts["patternSummary"].exists)
    let toggle = app.buttons["View as grayscale"]
    if !toggle.isHittable { app.swipeUp() }
    toggle.tap()
    let summary = app.staticTexts["patternSummary"]
    if !summary.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(summary.waitForExistence(timeout: 5), app.debugDescription)
    XCTAssertEqual(summary.label, "Seed 1 · 1738 bright pixels")
    for (name, expected) in [("Next seed", "Seed 2 · 1736 bright pixels"), ("Previous seed", "Seed 1 · 1738 bright pixels")] {
      let button = app.buttons[name]
      if !button.isHittable { app.swipeUp() }
      button.tap()
      let check = XCTNSPredicateExpectation(predicate: NSPredicate(format: "label == %@", expected), object: summary)
      XCTAssertEqual(XCTWaiter.wait(for: [check], timeout: 10), .completed, app.debugDescription)
    }
    XCTAssertEqual(preview.label, first)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testPackageCTC() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 CTC fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the CTC fixture first.")
    app.buttons["Inspect model"].tap()
    let panel = app.buttons["CTC transcription · listen"]
    XCTAssertTrue(panel.waitForExistence(timeout: 10), app.debugDescription)
    panel.tap()
    let transcribe = app.buttons["Transcribe sample"]
    if !transcribe.isHittable { app.swipeUp() }
    transcribe.tap()
    let transcript = app.staticTexts["transcript"]
    if !transcript.waitForExistence(timeout: 3) { app.swipeUp() }
    XCTAssertTrue(transcript.waitForExistence(timeout: 10), app.debugDescription)
    XCTAssertEqual(transcript.label, "where is my brother now")
    let run = app.buttons["Stream sample"]
    if !run.waitForExistence(timeout: 2) { app.swipeUp() }
    XCTAssertTrue(run.waitForExistence(timeout: 5), app.debugDescription)
    run.tap()
    let final = app.staticTexts["speechFinal"]
    if !final.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(final.waitForExistence(timeout: 15), app.debugDescription)
    XCTAssertTrue(final.label.contains("2040 ms"))
    XCTAssertEqual(app.staticTexts["transcript"].label, "where is my brother now")
    XCTAssertFalse(app.staticTexts["speechDraft"].exists)
  }
}

extension PlaygroundUITests {
  @MainActor
  func testLiveEntry() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Paired fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the paired UI fixture first.")
    app.buttons["modelLimit"].tap()
    app.buttons["1024 MiB"].tap()
    app.buttons["Inspect model"].tap()
    let panel = app.buttons["Live transcription · live"]
    if !panel.waitForExistence(timeout: 3) || !panel.isHittable { app.swipeUp() }
    XCTAssertTrue(panel.waitForExistence(timeout: 10), app.debugDescription)
    panel.tap()
    let run = app.buttons["Stream sample"]
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let complete = app.staticTexts["Captions complete"]
    if !complete.waitForExistence(timeout: 6) { app.swipeUp() }
    XCTAssertTrue(complete.waitForExistence(timeout: 40), app.debugDescription)
    if !app.staticTexts["captions"].exists { app.swipeUp() }
    XCTAssertTrue(app.staticTexts["captions"].label.localizedCaseInsensitiveContains("brother"))
    XCTAssertTrue(app.staticTexts["captionTiming"].label.contains("Final · Compute RTF"))
    app.buttons["Word & token timestamps"].tap()
    XCTAssertTrue(app.staticTexts["captionTimeline"].label.contains("00:00."))
  }

  @MainActor
  func testPairedEntry() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Paired fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the paired UI fixture first.")
    app.buttons["modelLimit"].tap()
    app.buttons["1024 MiB"].tap()
    app.buttons["Inspect model"].tap()
    let first = app.buttons["Package transcription · first"]
    let panel = app.buttons["Package transcription · listen"]
    if !first.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(first.waitForExistence(timeout: 10), app.debugDescription)
    if !panel.isHittable { app.swipeUp() }
    panel.tap()
    let toggle = app.switches["Request timestamps"]
    if !toggle.isHittable { app.swipeUp() }
    toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
    XCTAssertEqual(toggle.value as? String, "1")
    let run = app.buttons["Transcribe bundled WAV"]
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let result = app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@ AND label CONTAINS %@", "brother", " s]")).firstMatch
    if !result.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(result.waitForExistence(timeout: 30), app.debugDescription)
  }

  @MainActor
  func testPackageTransducer() throws {
    let app = XCUIApplication()
    app.launch()
    app.tabBars.buttons["Models"].tap()
    let fixture = app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH %@", "00 Transducer fixture")).firstMatch
    try XCTSkipUnless(fixture.waitForExistence(timeout: 5), "Stage the transducer UI fixture first.")
    app.buttons["modelLimit"].tap()
    app.buttons["1024 MiB"].tap()
    app.buttons["Inspect model"].tap()
    try runTransducer(app)
  }

  @MainActor
  func testExploreTransducer() throws {
    let app = try exploreLargePackage("scenario.captions", title: "00 Transducer fixture", limit: 1024)
    try runTransducer(app)
  }

  @MainActor
  private func runTransducer(_ app: XCUIApplication) throws {
    let first = app.buttons["Streaming transducer · first"]
    let panel = app.buttons["Streaming transducer · listen"]
    if !first.waitForExistence(timeout: 5) { app.swipeUp() }
    XCTAssertTrue(first.waitForExistence(timeout: 10), app.debugDescription)
    if !panel.isHittable { app.swipeUp() }
    panel.tap()
    let run = app.buttons["Stream sample"]
    if !run.isHittable { app.swipeUp() }
    run.tap()
    let complete = app.staticTexts["Captions complete"]
    if !complete.waitForExistence(timeout: 8) { app.swipeUp() }
    XCTAssertTrue(complete.waitForExistence(timeout: 45), app.debugDescription)
    let captions = app.staticTexts["captions"]
    if !captions.exists { app.swipeUp() }
    XCTAssertTrue(captions.label.localizedCaseInsensitiveContains("brother"), captions.label)
    XCTAssertTrue(app.staticTexts["captionTiming"].label.contains("Compute RTF"))
  }
}
