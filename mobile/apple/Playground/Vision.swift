import CoreTransferable
import ImageIO
import NXRT
import NXRTHub
import PhotosUI
import SwiftUI

private enum PhotoError: LocalizedError {
  case image, scores
  var errorDescription: String? {
    switch self {
    case .image: "Choose a readable image up to 32 MiB and 50 megapixels."
    case .scores: "Expected 1,000 finite MobileNetV2 scores and matching labels."
    }
  }
}

struct Photo: Transferable {
  let preview: CGImage
  let rgb: Tensor

  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(importedContentType: .image) { file in try Photo(file.file) }
  }

  init(_ url: URL) throws {
    guard let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
          size <= 32 << 20,
          let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let w = properties[kCGImagePropertyPixelWidth] as? Int,
          let h = properties[kCGImagePropertyPixelHeight] as? Int,
          w > 0, h > 0, w <= 50_000_000 / h,
          let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 1536
          ] as CFDictionary) else { throw PhotoError.image }
    try self.init(image)
  }

  init(_ image: CGImage) throws {
    let edge = 224
    let count = edge * edge
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(data: nil, width: edge, height: edge, bitsPerComponent: 8,
                              bytesPerRow: edge * 4, space: space,
                              bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue),
          let data = ctx.data else { throw PhotoError.image }
    let scale = CGFloat(edge) / CGFloat(min(image.width, image.height))
    let width = CGFloat(image.width) * scale, height = CGFloat(image.height) * scale
    ctx.setFillColor(gray: 0, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: edge, height: edge))
    ctx.draw(image, in: CGRect(x: (224 - width)/2, y: (224 - height)/2, width: width, height: height))
    guard let crop = ctx.makeImage() else { throw PhotoError.image }
    preview = crop
    let bytes = data.assumingMemoryBound(to: UInt8.self)
    var pixels = Data(count: count * 3)
    pixels.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
      for i in 0..<count {
        for c in 0..<3 { out[i * 3 + c] = bytes[i * 4 + c] }
      }
    }
    rgb = Tensor(dataType: 2, shape: [1, 224, 224, 3], bytes: pixels)
  }

  static func load(_ item: PhotosPickerItem?) async throws -> Photo {
    let photo: Photo
    if let item {
      guard let imported = try await item.loadTransferable(type: Photo.self) else { throw PhotoError.image }
      photo = imported
    } else {
      guard let url = Bundle.main.url(forResource: "chelsea", withExtension: "png") else { throw PhotoError.image }
      photo = try Photo(url)
    }
    try Task.checkCancellation()
    return photo
  }

  static func normalizer(_ admission: HostAdmission) async throws -> Session {
    guard let graph = Bundle.main.url(forResource: "mobilenet_input.onnx", withExtension: "textproto") else {
      throw LabError("Missing MobileNet preprocessing graph. Reinstall Playground.")
    }
    return try await Session.load(graph, admission: admission)
  }

  func normalized(admission: HostAdmission) async throws -> Tensor {
    let prepare = try await Self.normalizer(admission)
    let inputs: [String: Tensor]
    do {
      inputs = try await prepare.run(["rgb": rgb], outputs: ["input"])
    } catch {
      await prepare.close()
      throw error
    }
    await prepare.close()
    try Task.checkCancellation()
    guard let input = inputs["input"] else { throw LabError("Missing normalized pixels. Reinstall Playground.") }
    return input
  }

  typealias Prediction = (preview: CGImage, labels: String, subject: String)

  static func withClassifier(pin: HubArtifact, root: URL, admission: HostAdmission,
                             run: @MainActor @Sendable (Classifier) async throws -> Void) async throws {
    guard let url = Bundle.main.url(forResource: "synset", withExtension: "txt") else { throw PhotoError.scores }
    let labels = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
    let prepare = try await normalizer(admission)
    do {
      let model = try await Session.load(pin.open(in: root), maxLoadBytes: 16_000_000, admission: admission)
      do {
        try await run(Classifier(prepare: prepare, model: model, labels: labels))
      } catch {
        await model.close()
        throw error
      }
      await model.close()
    } catch {
      await prepare.close()
      throw error
    }
    await prepare.close()
  }
}

struct Classifier: Sendable {
  let prepare: Session
  let model: Session
  let labels: [Substring]

  func classify(_ photo: Photo) async throws -> Photo.Prediction {
    try Task.checkCancellation()
    let inputs = try await prepare.run(["rgb": photo.rgb], outputs: ["input"])
    try Task.checkCancellation()
    let output = try await model.run(inputs, outputs: ["output"])
    guard let scores = try output["output"]?.floats(), scores.count == 1000, labels.count == scores.count,
          scores.allSatisfy(\.isFinite), let best = scores.max() else { throw PhotoError.scores }
    let weights = scores.map { exp(Double($0) - Double(best)) }
    let total = weights.reduce(0, +)
    let top = weights.indices.sorted { weights[$0] > weights[$1] }.prefix(3)
    func name(_ i: Int) -> String { String(labels[i].dropFirst(10).prefix { $0 != "," }) }
    guard let first = top.first else { throw PhotoError.scores }
    return (photo.preview, top.map { i in
      let label = name(i)
      return "\(label) · " + String(format: "%.1f%%", 100 * weights[i] / total)
    }.joined(separator: "\n"), name(first))
  }
}

// Use the scene that owns this form, including in a multi-window app.
private struct CameraViewport: UIViewRepresentable {
  let anchor = UIView()
  func makeUIView(context: Context) -> UIView { anchor }
  func updateUIView(_ view: UIView, context: Context) {}
  var rotation: CGImagePropertyOrientation {
    switch anchor.window?.windowScene?.interfaceOrientation {
    case .landscapeRight: .up
    case .landscapeLeft: .down
    case .portraitUpsideDown: .left
    default: .right
    }
  }
}

struct PhotoLab: View {
  static let pin: HubArtifact? = {
    guard let url = Bundle.main.url(forResource: "mobilenet", withExtension: "json") else { return nil }
    return try? HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 16_000_000)
  }()
  let pin: HubArtifact
  let root: URL
  let admission: HostAdmission
  let openStory: ((String) -> Void)?
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var item: PhotosPickerItem?
  @Binding var capturing: Bool
  @State private var viewport = CameraViewport()
  @State private var result: Photo.Prediction?
  @State private var count = 0
  @State private var cameraError: String?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section("Classify a photo · CPU") {
      Text("Only the center square is classified. Photos stay on this device.").font(.footnote)
        .background(viewport)
      Button("Try sample photo") { predict(nil) }
      PhotosPicker("Choose photo", selection: $item, matching: .images)
        .onChange(of: item) { selected in
          if let selected { item = nil; predict(selected) }
        }
      if !capturing { Button("Start live camera") { live() } }
      if let cameraError { Text(cameraError).foregroundStyle(.red).accessibilityIdentifier("cameraError") }
      if let (preview, labels, subject) = result {
        Text(labels).accessibilityIdentifier("photoLabels")
        if capturing {
          Text("Classified frames \(count)").accessibilityIdentifier("cameraFrames")
        } else if let openStory {
          Button("Use top label in story") { openStory("Once upon a time, there was a \(subject)") }
        } else {
          Text("Install TinyStories first to write a story from the top label.").font(.footnote)
        }
        Image(decorative: preview, scale: 1).resizable().aspectRatio(contentMode: .fit)
      }
    }
    .onChange(of: phase) { if $0 == .background { result = nil } }
  }

  private func predict(_ selected: PhotosPickerItem?) {
    result = nil
    cameraError = nil
    start {
      let photo = try await Photo.load(selected)
      try await Photo.withClassifier(pin: pin, root: root, admission: admission) { classifier in
        let prediction = try await classifier.classify(photo)
        try Task.checkCancellation()
        result = prediction
      }
    }
  }

  private func live() {
    start {
      cameraError = nil
      result = nil
      count = 0
      do {
        try await LiveCamera.authorize()
        // A system permission sheet briefly makes the scene inactive.
        while phase == .inactive { try await Task.sleep(for: .milliseconds(50)) }
        try Task.checkCancellation()
        guard phase == .active else { return }
        capturing = true
        defer { capturing = false; result = nil }
        try await Photo.withClassifier(pin: pin, root: root, admission: admission) { classifier in
          let camera = LiveCamera()
          do {
            while true {
              let frame = try await camera.next(viewport.rotation)
              let prediction = try await classifier.classify(frame)
              try Task.checkCancellation()
              result = prediction
              count += 1
              try await Task.sleep(for: .milliseconds(250))
            }
          } catch {
            await camera.stop()
            throw error
          }
        }
      } catch {
        if !Task.isCancelled { cameraError = error.localizedDescription }
      }
    }
  }
}
