import PlaygroundKit
import CoreTransferable
import ImageIO
import NXRT
import NXRTWorkflow
import NXRTModelSource
import NXRTHub
import PhotosUI
import SwiftUI

private enum PhotoError: LocalizedError {
  case image
  var errorDescription: String? {
    switch self {
    case .image: "Choose a readable image up to 32 MiB and 50 megapixels."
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

  init(_ image: CGImage, crop: (width: Int, height: Int)? = nil) throws {
    let w = crop?.width ?? image.width, h = crop?.height ?? image.height
    let count = w * h
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                              bytesPerRow: w * 4, space: space,
                              bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue),
          let data = ctx.data else { throw PhotoError.image }
    let scale = max(CGFloat(w) / CGFloat(image.width), CGFloat(h) / CGFloat(image.height))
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

  static func load(_ item: PhotosPickerItem?, width: Int = 224, height: Int = 224) async throws -> Photo {
    let original = try await source(item)
    return try Photo(original.preview, crop: (width, height))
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

  typealias Prediction = (preview: CGImage, labels: String, subject: String?)

  static func withImageModel(_ graph: URL, admission: ConcurrencyLimiter,
                             run: @MainActor @Sendable (Classifier) async throws -> Void) async throws {
    let directory = try Stage.assembleBundled("mobilenet/rgb", files: [(graph, "model.onnx")])
    defer { try? FileManager.default.removeItem(at: directory) }
    try await Model.withInspected(directory, maxLoadBytes: 16_000_000, admission: admission) { owner in
      try await run(Classifier(model: owner.prepareClassifier()))
    }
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
    let summary = result.ranking.indices.prefix(3).enumerated().map { position, id in
      let name = result.labels.isEmpty ? "Class \(id)" : result.labels[position]
      return "\(name) · " + String(format: "%.1f%%", 100 * result.ranking.probabilities[position])
    }.joined(separator: "\n")
    return (try Photo.image(result.canvas), summary, result.labels.first)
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
      try await Model.withInspected(open(), maxLoadBytes: limit, admission: admission) { owner in
        try await run(Classifier(model: owner.prepareClassifier(entry: entry)))
      }
    }
  }

  func segment(_ rgb: Tensor, admission: ConcurrencyLimiter) async throws -> (canvas: Tensor, mask: Tensor) {
    switch self {
    case .catalog(let pin, let root):
      return try await Stage.withModel("u2netp", pin.open(in: root), maxLoadBytes: 5_000_000, admission: admission) {
        try await $0.prepareForeground().segmentAligned(rgb)
      }
    case .package(let open, let entry, let limit):
      return try await Model.withInspected(open(), maxLoadBytes: limit, admission: admission) { owner in
        return try await owner.prepareForeground(entry: entry).segmentAligned(rgb)
      }
    }
  }
}

struct PhotoLab: View {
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
        } else if subject == nil {
          Text("This model provides class IDs without labels.").font(.footnote)
        } else if let subject {
          if let openStory {
            Button("Use top label in story") { openStory("Once upon a time, there was a \(subject)") }
          }
          KeepText(text: subject)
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
    var legend: [Region] = []
  }

  struct Region {
    let label: String
    let color: Color
    let count: Int
  }

  static func render(_ rgb: Tensor, classes: Tensor, capability: Model.Descriptor.SemanticCapability) throws -> Result {
    let original = try Photo.image(rgb)
    let ids = try classes.int64s()
    guard classes.shape == Array(rgb.shape.prefix(3)), ids.count == original.width * original.height else {
      throw LabError("Expected one class per source pixel.")
    }
    let palette = capability.labels.indices.map { id in
      // An odd stride permutes the 24-bit RGB space. Keep both previews identical.
      let color = 0x28c3dc + id * 0x9e3779
      return [UInt8(truncatingIfNeeded: color >> 16), UInt8(truncatingIfNeeded: color >> 8), UInt8(truncatingIfNeeded: color)]
    }
    var counts = [Int](repeating: 0, count: palette.count)
    var pixels = [UInt8](rgb.bytes)
    var mask = [UInt8](repeating: 0, count: pixels.count)
    var labeled = 0
    for (i, id) in ids.enumerated() where id != capability.ignoreIndex {
      let index = Int(id)
      guard palette.indices.contains(index) else { throw LabError("Unknown semantic class.") }
      counts[index] += 1
      labeled += 1
      for c in 0..<3 {
        let offset = i * 3 + c
        mask[offset] = palette[index][c]
        pixels[offset] = UInt8((Int(pixels[offset]) + Int(mask[offset])) / 2)
      }
    }
    let legend = counts.indices.filter { counts[$0] > 0 }.map { id in
      let c = palette[id].map { Double($0) / 255 }
      return Region(label: capability.labels[id], color: Color(red: c[0], green: c[1], blue: c[2]), count: counts[id])
    }.sorted { $0.count > $1.count }
    func image(_ bytes: [UInt8]) throws -> CGImage {
      try Photo.image(Tensor(dataType: 2, shape: rgb.shape, bytes: Data(bytes)))
    }
    return try Result(images: [image(pixels), image(mask), original], percent: labeled * 100 / ids.count, legend: legend)
  }

  static func predict(_ item: PhotosPickerItem?, source: VisionSource,
                      admission: ConcurrencyLimiter, semantic: Bool = false) async throws -> Result {
    let photo = try await Photo.source(item)
    if semantic {
      guard case .package(let open, let entry, let limit) = source else { throw LabError("Select a semantic workflow.") }
      return try await Model.withInspected(open(), maxLoadBytes: limit, admission: admission) { owner in
        let model = try await owner.prepareSemanticSegmentation(entry: entry)
        let classes = try await model.segment(photo.rgb)
        try Task.checkCancellation()
        return try render(photo.rgb, classes: classes, capability: model.capability)
      }
    }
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
  let source: VisionSource
  let admission: ConcurrencyLimiter
  var semantic = false
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var item: PhotosPickerItem?
  @State private var result: SegmentPhoto.Result?
  @State private var mode = 0
  @Environment(\.scenePhase) private var phase
  private let labels = ["Overlay", "Mask", "Original"]

  var body: some View {
    Section(semantic ? "Semantic segmentation · CPU" : "Foreground segmentation · CPU") {
      Text(semantic ? "Color regions by class. Ignored pixels stay unchanged in the overlay." : "Highlight the main subject in teal. The entire photo stays on this device.").font(.footnote)
      Button("Segment sample") { run(nil) }
      PhotosPicker("Choose photo to segment", selection: $item, matching: .images)
        .onChange(of: item) { selected in
          if let selected { item = nil; run(selected) }
        }
      if let result {
        if semantic {
          Text("Labeled · \(result.percent)% of source · \(result.legend.count) classes")
          ForEach(result.legend.prefix(12).indices, id: \.self) { i in
            let region = result.legend[i]
            HStack {
              Circle().fill(region.color).frame(width: 14, height: 14)
              Text(region.label)
              Spacer()
              Text("\(region.count) px").foregroundStyle(.secondary)
            }
          }
          if result.legend.count > 12 { Text("Showing the 12 largest classes.") }
        } else {
          Text("Foreground · \(result.percent)% of model canvas").accessibilityIdentifier("foreground")
        }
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
      let prediction = try await SegmentPhoto.predict(selected, source: source, admission: admission, semantic: semantic)
      try Task.checkCancellation()
      if phase != .background { result = prediction }
    }
  }
}

struct KolamLab: View {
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

struct PromptLab: View {
  let root: URL
  let source: VisionSource
  let admission: ConcurrencyLimiter
  let capability: Model.Descriptor.PromptableCapability
  @State private var item: PhotosPickerItem?
  @State private var showing = false

  var body: some View {
    Button("Mark sample photo") { item = nil; showing = true }
    PhotosPicker("Choose photo to mark", selection: $item, matching: .images)
      .onChange(of: item) { if $0 != nil { showing = true } }
      .sheet(isPresented: $showing, onDismiss: { item = nil }) {
        PromptEditor(lab: self, item: item)
      }
  }
}

struct PromptDraft {
  var points: [PromptImage.Point] = []
  var corner: CGPoint?
  var box: PromptImage.Box?

  var role: String {
    box == nil ? "points" : points.isEmpty ? "box" : "points_box"
  }

  func ready(_ capability: Model.Descriptor.PromptableCapability, refine: Bool = false) -> Bool {
    let edit = refine ? "refine_" + role : role
    guard capability.edits.contains(edit), corner == nil, box != nil || !points.isEmpty else { return false }
    if case .fixed(let n) = capability.pointCounts[edit] { return n == points.count }
    return true
  }

  mutating func mark(_ p: CGPoint, tool: Int) {
    guard (0...1).contains(p.x), (0...1).contains(p.y) else { return }
    if tool == 2 {
      box = nil
      if let start = corner {
        guard p.x != start.x && p.y != start.y else { return }
        box = .init(left: Float(min(start.x, p.x)), top: Float(min(start.y, p.y)),
                    right: Float(max(start.x, p.x)), bottom: Float(max(start.y, p.y)))
        corner = nil
      } else { corner = p }
    } else {
      points.append(.init(x: Float(p.x), y: Float(p.y), include: tool == 0))
    }
  }
}

private struct PromptEditor: View {
  let lab: PromptLab
  let item: PhotosPickerItem?
  @Environment(\.dismiss) private var dismiss
  @Environment(\.scenePhase) private var phase
  @State private var preview: CGImage?
  @State private var draft = PromptDraft()
  @State private var tool = 0
  @State private var applied = false
  @State private var busy = true
  @State private var message: String?
  @State private var commands: AsyncStream<Edit>.Continuation?

  private struct Edit: Sendable {
    let draft: PromptDraft
    let refine: Bool
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(spacing: 16) {
          if let preview {
            let roles = lab.capability.edits
            Picker("Mark", selection: $tool) {
              if roles.contains(where: { $0.contains("points") }) {
                Text("Include").tag(0)
                Text("Exclude").tag(1)
              }
              if roles.contains(where: { $0.contains("box") }) { Text("Box").tag(2) }
            }.pickerStyle(.segmented)
            Text(tool == 2 ? "Tap two opposite corners." : "Tap the photo to mark a point.")
            canvas(preview)
            if draft.corner != nil {
              Text("Tap the opposite corner to finish the box.")
            } else if !roles.contains(draft.role) {
              Text(draft.role == "points_box" ? "Clear marks and use points or a box separately."
                   : "Mark both a box and a point.")
            } else if case .fixed(let n) = lab.capability.pointCounts[draft.role], n != draft.points.count {
              Text("Apply requires exactly \(n) point(s).")
            }
            Text("\(draft.points.count) points" + (draft.box == nil ? "" : " · 1 box"))
            HStack {
              Button("Clear marks") { draft = PromptDraft() }
              if roles.contains(draft.role) {
                Button("Apply") { submit(false) }.buttonStyle(.borderedProminent).disabled(!draft.ready(lab.capability))
              }
              if applied && roles.contains("refine_" + draft.role) {
                Button("Refine") { submit(true) }.disabled(!draft.ready(lab.capability, refine: true))
              }
            }
          }
          if busy { ProgressView(preview == nil ? "Encoding photo…" : "Updating mask…") }
          if let message { Text(message).foregroundStyle(.red) }
        }.padding().disabled(busy)
      }
      .navigationTitle("Mark a region")
      .toolbar { Button("Done") { dismiss() } }
    }
    .task { await run() }
    .onChange(of: phase) { if $0 == .background { dismiss() } }
    .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in dismiss() }
    .onDisappear { commands?.finish() }
  }

  private func submit(_ refine: Bool) {
    busy = true
    message = nil
    commands?.yield(Edit(draft: draft, refine: refine))
  }

  private func canvas(_ image: CGImage) -> some View {
    Image(image, scale: 1, label: Text("Interactive mask")).resizable()
      .aspectRatio(CGFloat(image.width) / CGFloat(image.height), contentMode: .fit)
      .overlay {
        GeometryReader { proxy in
          let size = proxy.size
          ZStack(alignment: .topLeading) {
            Color.clear
            ForEach(draft.points.indices, id: \.self) { i in
              let p = draft.points[i]
              Image(systemName: p.include ? "plus.circle.fill" : "minus.circle.fill")
                .foregroundStyle(.white, p.include ? .green : .red)
                .position(x: CGFloat(p.x) * size.width, y: CGFloat(p.y) * size.height)
            }
            if let c = draft.corner {
              Circle().fill(.yellow).frame(width: 10, height: 10)
                .position(x: c.x * size.width, y: c.y * size.height)
            }
            if let b = draft.box {
              Rectangle().stroke(.yellow, lineWidth: 2)
                .frame(width: CGFloat(b.right - b.left) * size.width, height: CGFloat(b.bottom - b.top) * size.height)
                .offset(x: CGFloat(b.left) * size.width, y: CGFloat(b.top) * size.height)
            }
          }.contentShape(Rectangle()).onTapGesture { point in
            guard size.width > 0 && size.height > 0 else { return }
            draft.mark(CGPoint(x: point.x / size.width, y: point.y / size.height), tool: tool)
          }
        }
      }
  }

  @MainActor private func run() async {
    if !lab.capability.edits.contains("points") { tool = 2 }
    do {
      guard case .package(let open, let entry, let limit) = lab.source else { throw LabError("Choose a package.") }
      let photo = try await Photo.source(item)
      try await ModelStore.shared.withLease(lab.root) { @MainActor in
        try await Model.withInspected(open(), maxLoadBytes: limit, admission: lab.admission) { owner in
          let model = try await owner.preparePromptableSegmentation(entry: entry)
          var current = try await model.encode(photo.rgb)
          let stream = AsyncStream<Edit>.makeStream(bufferingPolicy: .bufferingNewest(1))
          commands = stream.continuation
          preview = photo.preview
          busy = false
          for await command in stream.stream {
            try Task.checkCancellation()
            do {
              current = try await current.edit(points: command.draft.points, box: command.draft.box, refine: command.refine)
              guard let mask = current.mask else { throw LabError("Missing mask.") }
              preview = try await Self.overlay(photo.rgb, mask)
              applied = true
              draft = PromptDraft()
            } catch { message = error.localizedDescription }
            busy = false
          }
        }
      }
    } catch { message = error.localizedDescription; busy = false }
  }

  private nonisolated static func overlay(_ rgb: Tensor, _ mask: Tensor) async throws -> CGImage {
    let scores = try mask.floats()
    var pixels = [UInt8](rgb.bytes)
    guard scores.count * 3 == pixels.count else { throw LabError("Mask and source sizes differ.") }
    for i in scores.indices where scores[i] >= 0.5 {
      pixels[3 * i] /= 2
      pixels[3 * i + 1] = UInt8((Int(pixels[3 * i + 1]) + 230) / 2)
      pixels[3 * i + 2] = UInt8((Int(pixels[3 * i + 2]) + 210) / 2)
    }
    return try Photo.image(Tensor(dataType: 2, shape: rgb.shape, bytes: Data(pixels)))
  }
}


struct LiveSubtitles {
  private(set) var committed = [String]()
  private(set) var draft: String?

  mutating func apply(_ update: CaptionUpdate) {
    switch update {
    case .idle: break
    case .retract: draft = nil
    case .draft(_, _, let text): draft = text
    case .commit(_, _, let text):
      committed = Array(committed.suffix(2)) + [text]
      draft = nil
    }
  }
}

struct VideoCaptionLab: View {
  let root: URL
  let source: VisionSource
  let admission: ConcurrencyLimiter
  let capability: Model.Descriptor.VideoCaptionCapability
  @State private var showing = false
  @State private var front = true

  var body: some View {
    DisclosureGroup("Live captions · \(capability.languages.source) → \(capability.languages.target)") {
      Toggle("Front camera", isOn: $front)
      Text("Keep your face, hands and upper body in view. Frames stay on this device.").font(.footnote)
      Button("Start live captions") { showing = true }
        .sheet(isPresented: $showing) { CaptionSession(lab: self, front: front) }
    }
  }
}

private struct CaptionSession: View {
  let lab: VideoCaptionLab
  let front: Bool
  @Environment(\.dismiss) private var dismiss
  @Environment(\.scenePhase) private var phase
  @State private var viewport = CameraViewport()
  @State private var preview: CGImage?
  @State private var subtitles = LiveSubtitles()
  @State private var finishing = false
  @State private var stopped = false
  @State private var message: String?

  var body: some View {
    NavigationStack {
      VStack(spacing: 12) {
        if let preview {
          Image(preview, scale: 1, label: Text("Live video")).resizable().scaledToFit()
            .scaleEffect(x: front ? -1 : 1, y: 1)
        } else if !stopped { ProgressView("Opening camera…") }
        if let message { Text(message).foregroundStyle(.red) }
        ScrollView {
          ForEach(subtitles.committed.indices, id: \.self) { i in
            Text(subtitles.committed[i]).font(.title3)
          }
          if let draft = subtitles.draft { Text(draft).italic().foregroundStyle(.secondary) }
        }.frame(maxHeight: 180)
        if !stopped {
          Button(finishing ? "Finishing…" : "Finish") { finishing = true }
            .buttonStyle(.borderedProminent).disabled(finishing || preview == nil)
        }
      }.padding().background(viewport)
      .navigationTitle("Live captions")
      .toolbar { Button(stopped ? "Done" : "Cancel") { dismiss() } }
    }
    .task { await run() }
    .onChange(of: phase) { if $0 == .background || ($0 == .inactive && preview != nil) { dismiss() } }
    .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in dismiss() }
  }

  @MainActor private func run() async {
    let camera = LiveCamera(front: front)
    do {
      try await LiveCamera.authorize(front: front)
      while phase == .inactive { try await Task.sleep(for: .milliseconds(50)) }
      try Task.checkCancellation()
      guard phase == .active, case .package(let open, let entry, let limit) = lab.source else {
        throw LabError("Reopen the video package while Playground is active.")
      }
      try await ModelStore.shared.withLease(lab.root) { @MainActor in
        try await Model.withInspected(open(), maxLoadBytes: limit, admission: lab.admission) { owner in
          let model = try await owner.prepareVideoCaption(entry: entry)
          while true {
            let frame = try await camera.nextFrame(viewport.rotation)
            try Task.checkCancellation()
            let last = finishing
            preview = frame.photo.preview
            let update = try await model.push(frame.photo.rgb, captureUs: frame.captureUs, finalFrame: last)
            try Task.checkCancellation()
            subtitles.apply(update)
            if last { break }
          }
        }
      }
    } catch {
      if !Task.isCancelled { message = error.localizedDescription }
    }
    await camera.stop()
    preview = nil
    subtitles.apply(.retract)
    stopped = true
  }
}
