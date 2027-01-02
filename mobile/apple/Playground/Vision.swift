import PlaygroundKit
import CoreTransferable
import ImageIO
import NXRT
import NXRTWorkflow
import NXRTHub
import PhotosUI
import SwiftUI

private enum PhotoError: LocalizedError {
  case image, scores
  var errorDescription: String? {
    switch self {
    case .image: "Choose a readable image up to 32 MiB and 50 megapixels."
    case .scores: "Expected image scores and matching labels."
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

  init(_ image: CGImage, lab: Bool = false) throws {
    let w = lab ? 224 : image.width, h = lab ? 224 : image.height
    let count = w * h
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                              bytesPerRow: w * 4, space: space,
                              bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue),
          let data = ctx.data else { throw PhotoError.image }
    let scale = lab ? CGFloat(w) / CGFloat(min(image.width, image.height)) : 1
    let width = CGFloat(image.width) * scale, height = CGFloat(image.height) * scale
    ctx.setFillColor(gray: 0, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.draw(image, in: CGRect(x: (CGFloat(w) - width)/2, y: (CGFloat(h) - height)/2, width: width, height: height))
    guard let crop = ctx.makeImage() else { throw PhotoError.image }
    preview = crop
    let bytes = data.assumingMemoryBound(to: UInt8.self)
    var pixels = Data(count: count * 3)
    pixels.withUnsafeMutableBytes { (out: UnsafeMutableRawBufferPointer) in
      for i in 0..<count {
        for c in 0..<3 { out[i * 3 + c] = bytes[i * 4 + c] }
      }
    }
    rgb = Tensor(dataType: 2, shape: [1, Int64(h), Int64(w), 3], bytes: pixels)
  }

  static func load(_ item: PhotosPickerItem?) async throws -> Photo {
    let original = try await source(item)
    return try Photo(original.preview, lab: true)
  }

  static func source(_ item: PhotosPickerItem?) async throws -> Photo {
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

  static func normalizer(_ admission: ConcurrencyLimiter) async throws -> Stage {
    guard let graph = Bundle.main.url(forResource: "mobilenet_input.onnx.textproto", withExtension: nil) else {
      throw LabError("Missing MobileNet preprocessing graph. Reinstall Playground.")
    }
    return try await Stage.load("normalize", graph, admission: admission)
  }

  func normalized(admission: ConcurrencyLimiter) async throws -> Tensor {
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

  static func withImageModel(_ graph: URL, admission: ConcurrencyLimiter,
                             run: @MainActor @Sendable (Classifier) async throws -> Void) async throws {
    let directory = try Stage.assemble(Speech.resource("workflows").appendingPathComponent("mobilenet/rgb.json"),
      files: [(graph, "model.onnx"), (Speech.resource("synset.txt"), "synset.txt"),
              (Speech.resource("mobilenet_input.onnx.textproto"), "input.onnx.textproto")])
    defer { try? FileManager.default.removeItem(at: directory) }
    let owner = try await Model.inspect(directory, maxLoadBytes: 16_000_000, admission: admission)
    do {
      try await run(Classifier(model: owner.prepareClassifier()))
    } catch {
      await owner.close()
      throw error
    }
    await owner.close()
  }

  static func image(_ rgb: Tensor) throws -> CGImage {
    guard rgb.dataType == 2, rgb.shape.count == 4, rgb.shape[0] == 1, rgb.shape[3] == 3,
          (1...4096).contains(rgb.shape[1]), (1...4096).contains(rgb.shape[2]),
          rgb.shape[1] * rgb.shape[2] * 3 == rgb.bytes.count else { throw PhotoError.image }
    let w = Int(rgb.shape[2]), h = Int(rgb.shape[1])
    guard let data = CGDataProvider(data: rgb.bytes as CFData),
          let space = CGColorSpace(name: CGColorSpace.sRGB),
          let result = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24,
                               bytesPerRow: w * 3, space: space, bitmapInfo: [], provider: data,
                               decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    else { throw PhotoError.image }
    return result
  }
}

struct Classifier: Sendable {
  let model: ClassificationModel

  func classify(_ photo: Photo) async throws -> Photo.Prediction {
    try Task.checkCancellation()
    let result = try await model.classifyImage(photo.rgb)
    guard let first = result.labels.first else { throw PhotoError.scores }
    let summary = zip(result.labels, result.ranking.probabilities).prefix(3).map { name, probability in
      "\(name) · " + String(format: "%.1f%%", 100 * probability)
    }.joined(separator: "\n")
    return (try Photo.image(result.canvas), summary, first)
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

enum VisionSource: Sendable {
  case catalog(HubArtifact, URL)
  case package(@Sendable () async throws -> URL, entry: String?, limit: Int)

  @MainActor func withClassifier(admission: ConcurrencyLimiter,
                                 run: @MainActor @Sendable (Classifier) async throws -> Void) async throws {
    switch self {
    case .catalog(let pin, let root):
      try await Photo.withImageModel(pin.open(in: root), admission: admission, run: run)
    case .package(let open, let entry, let limit):
      let owner = try await Model.inspect(open(), maxLoadBytes: limit, admission: admission)
      do {
        try await run(Classifier(model: owner.prepareClassifier(entry: entry)))
      } catch {
        await owner.close()
        throw error
      }
      await owner.close()
    }
  }

  func segment(_ rgb: Tensor, admission: ConcurrencyLimiter) async throws -> (canvas: Tensor, mask: Tensor) {
    switch self {
    case .catalog(let pin, let root):
      return try await Stage.withModel("u2netp", pin.open(in: root), maxLoadBytes: 5_000_000, admission: admission) {
        try await $0.prepareForeground().segmentAligned(rgb)
      }
    case .package(let open, let entry, let limit):
      let owner = try await Model.inspect(open(), maxLoadBytes: limit, admission: admission)
      do {
        let output = try await owner.prepareForeground(entry: entry).segmentAligned(rgb)
        await owner.close()
        return output
      } catch {
        await owner.close()
        throw error
      }
    }
  }
}

struct PhotoLab: View {
  static let pin: HubArtifact? = {
    guard let url = Bundle.main.url(forResource: "mobilenet", withExtension: "json") else { return nil }
    return try? HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 16_000_000)
  }()
  let source: VisionSource
  let admission: ConcurrencyLimiter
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
      Text("The workflow sets the image crop and scale. Photos stay on this device.").font(.footnote)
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
      let photo = try await Photo.source(selected)
      try await source.withClassifier(admission: admission) { classifier in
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
        try await source.withClassifier(admission: admission) { classifier in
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

enum SegmentPhoto {
  struct Result {
    let images: [CGImage]
    let percent: Int
  }

  static func predict(_ item: PhotosPickerItem?, source: VisionSource,
                      admission: ConcurrencyLimiter) async throws -> Result {
    let photo = try await Photo.source(item)
    let output = try await source.segment(photo.rgb, admission: admission)
    try Task.checkCancellation()
    let scores = try output.mask.floats()
    let count = scores.count
    let original = try Photo.image(output.canvas)
    guard count == original.width * original.height, scores.allSatisfy({ (0...1).contains($0) }) else {
      throw LabError("Expected one foreground probability per pixel.")
    }
    var pixels = [UInt8](output.canvas.bytes)
    var selected = 0
    var mask = [UInt8](repeating: 0, count: count * 3)
    for (i, score) in scores.enumerated() {
      for c in 0..<3 { mask[i * 3 + c] = UInt8(score * 255) }
      if score >= 0.5 {
        selected += 1
        pixels[i * 3] /= 2
        pixels[i * 3 + 1] = UInt8((Int(pixels[i * 3 + 1]) + 230) / 2)
        pixels[i * 3 + 2] = UInt8((Int(pixels[i * 3 + 2]) + 210) / 2)
      }
    }
    func image(_ bytes: [UInt8]) throws -> CGImage {
      try Photo.image(Tensor(dataType: 2, shape: output.canvas.shape, bytes: Data(bytes)))
    }
    return try Result(images: [image(pixels), image(mask), original], percent: selected * 100 / count)
  }
}

struct SegmentLab: View {
  static let pin: HubArtifact? = {
    guard let url = Bundle.main.url(forResource: "u2netp", withExtension: "json") else { return nil }
    return try? HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 5_000_000)
  }()
  let source: VisionSource
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var item: PhotosPickerItem?
  @State private var result: SegmentPhoto.Result?
  @State private var mode = 0
  @Environment(\.scenePhase) private var phase
  private let labels = ["Overlay", "Mask", "Original"]

  var body: some View {
    Section("Foreground segmentation · CPU") {
      Text("Highlight the main subject in teal. The entire photo stays on this device.").font(.footnote)
      Button("Segment sample") { run(nil) }
      PhotosPicker("Choose photo to segment", selection: $item, matching: .images)
        .onChange(of: item) { selected in
          if let selected { item = nil; run(selected) }
        }
      if let result {
        Text("Foreground · \(result.percent)% of model canvas").accessibilityIdentifier("foreground")
        Image(result.images[mode], scale: 1, label: Text(labels[mode])).resizable().scaledToFit()
        Button("Show " + labels[(mode + 1) % 3].lowercased()) { mode = (mode + 1) % 3 }
      }
    }
    .onChange(of: phase) { if $0 == .background { result = nil } }
  }

  private func run(_ selected: PhotosPickerItem?) {
    start {
      result = nil
      mode = 0
      let prediction = try await SegmentPhoto.predict(selected, source: source, admission: admission)
      try Task.checkCancellation()
      if phase != .background { result = prediction }
    }
  }
}

struct KolamLab: View {
  static let pin: HubArtifact? = {
    guard let url = Bundle.main.url(forResource: "kolam", withExtension: "json") else { return nil }
    return try? HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 3_000_000)
  }()
  let pin: HubArtifact
  let root: URL
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  var body: some View {
    Section("Image generation · CPU") {
      Text("Generate a dot-grid pattern from noise. Replay a seed to compare devices.").font(.footnote)
      SamplingLab(capability: nil, sample: { seed in
        try await Stage.withModel("kolam", pin.open(in: root), maxLoadBytes: 3_000_000, admission: admission) { owner in
          try await owner.prepareSeededNormal().sample(seed: seed)
        }
      }, start: start)
    }
  }
}

struct SamplingLab: View {
  let capability: Model.Descriptor.SeededNormalCapability?
  let sample: (Int64) async throws -> Tensor
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var input = "1"
  @State private var result: SamplePreview?
  @State private var grayscale = false
  private let seeds = Model.Descriptor.SeededNormalCapability.validSeeds

  var body: some View {
    if let capability {
      Text("Noise · " + capability.noise.dtype + " → Sample · " + capability.sample.dtype).font(.caption)
      TextField("Seed", text: $input).keyboardType(.numberPad).accessibilityIdentifier("sampleSeed")
      Text("Enter a seed from 1 to " + String(seeds.upperBound) + ".").font(.caption)
      Button("Run sampler") { if let seed = Int64(input) { draw(seed) } }
        .disabled(!seeds.contains(Int64(input) ?? 0))
    } else if result == nil {
      Button("Generate pattern") { draw(1) }
    }
    if let result {
      if capability != nil {
        Text(result.summary).font(.caption).accessibilityIdentifier("samplePreview")
        if result.picture != nil {
          Button(grayscale ? "Hide grayscale" : "View as grayscale") { grayscale.toggle() }
        }
      }
      if let (image, count) = result.picture, capability == nil || grayscale {
        Text("Seed \(String(result.seed)) · \(String(count)) bright pixels").accessibilityIdentifier("patternSummary")
        Image(image, scale: 1, label: Text("Generated grayscale image")).resizable().interpolation(.none).scaledToFit()
      }
      Button(capability == nil ? "Next pattern" : "Next seed") {
        draw(result.seed == seeds.upperBound ? 1 : result.seed + 1)
      }
      Button(capability == nil ? "Previous pattern" : "Previous seed") {
        draw(result.seed == 1 ? seeds.upperBound : result.seed - 1)
      }
    }
  }

  private func draw(_ seed: Int64) {
    start {
      let output = try await sample(seed)
      try Task.checkCancellation()
      let preview = await SamplePreview.make(output, seed: seed)
      try Task.checkCancellation()
      if capability == nil && preview.picture == nil { throw LabError("Expected a grayscale image.") }
      input = String(seed)
      result = preview
    }
  }
}

struct SamplePreview: Sendable {
  let seed: Int64
  let summary: String
  let picture: (CGImage, Int)?

  nonisolated static func make(_ output: Tensor, seed: Int64) async -> Self {
    let text = EditorType(rawValue: output.dataType)?.preview(output.bytes) ?? "\(output.bytes.count) bytes"
    return Self(seed: seed, summary: "Seed \(seed) · \(output.shape) · \(text)", picture: grayscale(output))
  }

  private nonisolated static func grayscale(_ output: Tensor) -> (CGImage, Int)? {
    let shape = output.shape
    guard output.dataType == 1, shape.count == 2 || (shape.count == 3 && shape[0] == 1),
          let height = Int(exactly: shape[shape.count - 2]), (1...4096).contains(height),
          let width = Int(exactly: shape[shape.count - 1]), (1...4096).contains(width),
          height * width <= 1_000_000, output.bytes.count == height * width * 4,
          let values = try? output.floats(),
          values.allSatisfy({ (-0.001...1.001).contains($0) }),
          let data = CGDataProvider(data: Data(values.map { UInt8(clamping: Int($0 * 255)) }) as CFData),
          let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                              bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [],
                              provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { return nil }
    return (image, values.lazy.filter { $0 > 0.5 }.count)
  }
}
