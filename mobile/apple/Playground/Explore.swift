import PlaygroundKit
import NXRTWorkflow
import NXRT
import NXRTHub
import SwiftUI

enum Scenario: String, CaseIterable, Identifiable {
  case captions = "Live captions"
  case art = "Generate art"
  case voice = "Text to speech"
  case segment = "Segment a photo"
  case classify = "Classify a photo"
  case story = "Write a story"
  case decision = "Make a decision"
  case audio = "Transcribe audio"
  case digits = "Recognize digits"

  var id: String { rawValue }

  // Pick controls from SDK declarations. Keep the full report for cross-entry references.
  func presents(_ item: Model.Descriptor) -> Bool {
    switch self {
    case .classify: item.imageTask == .classification
    case .segment: item.imageTask == .foreground || item.imageTask == .semanticSegmentation || item.imageTask == .promptableSegmentation
    case .voice: item.synthesis != nil
    case .decision: item.entailment != nil
    case .art: item.seededNormal != nil
    case .audio: item.ctc != nil || item.speech != nil
    case .captions: item.videoCaption != nil || item.transducer != nil || item.utterances != nil || item.speech != nil
    case .story, .digits: false
    }
  }

  var description: String {
    switch self {
    case .captions: "Follow speech in 14 languages or load a video caption package."
    case .art: "Generate a geometric Kolam pattern from a random seed."
    case .voice: "Turn English text into spoken audio."
    case .segment: "Highlight a subject or label regions in a photo."
    case .classify: "Identify objects in your photos or try a sample image."
    case .story: "Start an English story and let TinyStories continue it."
    case .decision: "Route a support ticket and check which claims it supports."
    case .audio: "Turn an English recording into text."
    case .digits: "Draw a single number and recognize it locally."
    }
  }

  var symbol: String {
    switch self {
    case .captions: "captions.bubble.fill"
    case .art: "camera.macro"
    case .voice: "speaker.wave.3.fill"
    case .segment: "person.crop.rectangle"
    case .classify: "photo.fill"
    case .story: "text.book.closed.fill"
    case .decision: "checkmark.circle.fill"
    case .audio: "waveform"
    case .digits: "pencil.tip"
    }
  }

  var color: Color {
    switch self {
    case .captions, .digits: PlaygroundStyle.ink
    case .art: .orange
    case .decision: .green
    case .voice: .purple
    case .story: .pink
    case .segment, .audio: .teal
    case .classify: .blue
    }
  }
}

struct Explore: View {
  let admission: ConcurrencyLimiter
  @Environment(\.dynamicTypeSize) private var typeSize
  @Environment(\.colorScheme) private var scheme

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 18) {
          Label("NXRT Playground", systemImage: "square.stack.3d.up.fill")
            .foregroundStyle(PlaygroundStyle.ink).font(.subheadline.bold())
          Text("Choose a scenario").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
          NavigationLink(value: Scenario.captions) {
            VStack(alignment: .leading, spacing: 8) {
              HStack {
                Label("Live captions", systemImage: Scenario.captions.symbol).font(.title2.bold())
                Spacer()
                Image(systemName: "arrow.up.right").font(.headline)
              }
              Text("Transcribe speech in 14 languages").font(.subheadline)
              waveform.frame(height: 58).padding(.top, 6)
            }
            .padding(20).foregroundStyle(.white)
            .background(LinearGradient(colors: [Color(red: 0.20, green: 0.20, blue: 0.63),
                                                 Color(red: 0.35, green: 0.29, blue: 0.85)],
                                       startPoint: .topLeading, endPoint: .bottomTrailing),
                        in: RoundedRectangle(cornerRadius: 24))
          }.accessibilityIdentifier("scenario.captions")
          LazyVGrid(columns: [GridItem(.adaptive(minimum: typeSize.isAccessibilitySize ? 300 : 145, maximum: 370), spacing: 14)], spacing: 14) {
            ForEach(Scenario.allCases.dropFirst()) { scenario in
              NavigationLink(value: scenario) {
                VStack(alignment: .leading, spacing: 15) {
                  HStack {
                    Image(systemName: scenario.symbol)
                      .font(.system(size: 23, weight: .medium))
                      .foregroundStyle(scenario.color)
                      .frame(width: 46, height: 46)
                      .background(scenario.color.opacity(0.12), in: RoundedRectangle(cornerRadius: 15))
                    Spacer()
                    Image(systemName: "arrow.up.right").font(.subheadline).foregroundStyle(.secondary)
                  }
                  Text(scenario.rawValue).font(.headline).fixedSize(horizontal: false, vertical: true)
                }
                .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 21))
                .overlay(RoundedRectangle(cornerRadius: 21).stroke(.primary.opacity(scheme == .dark ? 0.12 : 0.06)))
              }.accessibilityLabel(scenario.rawValue).accessibilityHint(scenario.description)
            }
          }
          Label("Models run on this device. Downloads require your approval.", systemImage: "lock.fill")
            .font(.footnote).foregroundStyle(.secondary)
        }.padding(.horizontal, 20).padding(.vertical, 16).frame(maxWidth: 760)
      }
      .buttonStyle(.plain)
      .background(PlaygroundStyle.paper.ignoresSafeArea())
      .navigationBarHidden(true)
      .navigationDestination(for: Scenario.self) { scenario in
        if scenario == .digits {
          Handwriting(admission: admission)
        } else {
          Models(admission: admission, scenario: scenario)
        }
      }
    }
  }

  private var waveform: some View {
    Canvas { context, size in
      let count = 55
      let pitch = size.width / CGFloat(count)
      for i in 0..<count {
        let x = Double(i) / Double(count - 1)
        let envelope = pow(sin(x * .pi), 0.6) * (0.58 + 0.42 * cos(x * 6 * .pi))
        let h = size.height * (0.08 + envelope * (0.54 + 0.38 * abs(sin(39 * x))))
        let rect = CGRect(x: (CGFloat(i) + 0.2) * pitch, y: (size.height - h) / 2,
                          width: 0.60 * pitch, height: h)
        context.fill(Path(roundedRect: rect, cornerRadius: pitch / 2),
                     with: .color(Color(red: 0.55 + 0.45 * x, green: 0.99 - 0.27 * x, blue: 1)))
      }
    }.accessibilityHidden(true)
  }
}

/// Only bundled examples need pins. Package tools come from the SDK workflow report.
struct Examples: Sendable {
  private var selections: [Scenario: HubSelection] = [:]
  private(set) var starling: HubSelection?
  private(set) var unavailable: [String] = []

  subscript(scene: Scenario) -> HubSelection? { selections[scene] }

  private(set) var story: Stories?
  private(set) var decision: Decision?
  private(set) var voice: Synthesis?

  init(for scene: Scenario?, read: (String) throws -> Data = { name in
    guard let file = Bundle.main.url(forResource: name, withExtension: "json") else {
      throw CocoaError(.fileNoSuchFile)
    }
    return try Data(contentsOf: file)
  }) {
    func selection(_ model: String, _ cap: UInt64, _ companion: String? = nil) throws -> HubSelection {
      func pin(_ name: String) throws -> HubArtifact {
        try HubArtifact(descriptor: read(name), maxBytes: cap)
      }
      return try HubSelection(pin(model), companions: companion.map { [try pin($0)] } ?? [],
                              maxBytes: HubInstaller.ceiling)
    }
    func captions(_ name: String, _ folder: String) throws -> HubSelection {
      let files = try HubSelection(descriptor: read(name), maxBytes: HubInstaller.ceiling)
      _ = try CatalogFiles(folder, files)
      return files
    }
    // Speech and photo tools can send their output to another installed example.
    let requested: [Scenario]
    switch scene {
    case nil: requested = Scenario.allCases
    case .audio: requested = [.audio, .story, .decision]
    case .classify: requested = [.classify, .story]
    case let scene?: requested = [scene]
    }
    for task in requested {
      do {
        switch task {
        case .captions: selections[task] = try captions("cohere", "nanoFeatures")
        case .art: selections[task] = try selection("kolam", 3_000_000)
        case .voice:
          let pins = try selection("mms", 120_000_000, "mms_vocab")
          voice = Synthesis(files: try CatalogFiles("mms", pins))
          selections[task] = pins
        case .segment: selections[task] = try selection("u2netp", 5_000_000)
        case .classify: selections[task] = try selection("mobilenet", 16_000_000)
        case .story:
          let pins = try selection("tiny", 16_000_000, "tiny_tokenizer")
          story = Stories(files: try CatalogFiles("tiny", pins))
          selections[task] = pins
        case .decision:
          let pins = try selection("mnli", 32_000_000, "mnli_tokenizer")
          decision = Decision(files: try CatalogFiles("mnli", pins))
          selections[task] = pins
        case .audio: selections[task] = try selection("nemo", 30_000_000)
        case .digits: continue
        }
      } catch { unavailable.append(task.rawValue) }
    }
    if scene == nil {
      do { starling = try captions("starling", "starlingEncoder") }
      catch { unavailable.append("Starling") }
    }
  }
}

extension Stage {
  /// Resolve only app-owned resources. A downloaded document cannot request bundle files.
  static func assembleBundled(_ document: String, files: [(URL, String)]) throws -> URL {
    let base = try Speech.resource("workflows").appendingPathComponent(document)
    let data = try Data(contentsOf: base.appendingPathExtension("assets.json"))
    let assets = try JSONDecoder().decode([String: String].self, from: data)
    let bundled = try assets.map { (try Speech.resource($0.value), $0.key) }
    return try assemble(base.appendingPathExtension("json"), files: files + bundled)
  }
}

/// Bind bundled workflow aliases to exact Hub paths. Only pins open local files.
struct CatalogFiles: Sendable {
  private let metadata: URL
  let aliases: [String: HubArtifact]
  let samples: [HubArtifact]

  init(_ folder: String, _ selection: HubSelection) throws {
    struct Manifest: Decodable {
      let repository: String?
      let files: [String: String]
      let samples: [String]
    }
    let decoder = JSONDecoder()
    let url = try Speech.resource("workflows").appendingPathComponent(folder).appendingPathComponent("hub.json")
    let manifest = try decoder.decode(Manifest.self, from: Data(contentsOf: url))
    metadata = url.deletingLastPathComponent().appendingPathComponent("inference_metadata.json")
    var pins = [String: HubArtifact]()
    for pin in selection.files {
      let link = try decoder.decode(HubFileLink.self, from: pin.descriptor)
      guard manifest.repository == nil || manifest.repository == link.repository,
            pins.updateValue(pin, forKey: link.filename) == nil else {
        throw LabError("Unexpected repository or repeated Hub path in the example.")
      }
    }
    func bind(_ path: String) throws -> HubArtifact {
      guard let pin = pins.removeValue(forKey: path) else {
        throw LabError("Missing or repeated Hub path: \(path)")
      }
      return pin
    }
    aliases = try manifest.files.mapValues(bind)
    samples = try manifest.samples.map(bind)
    guard pins.isEmpty else { throw LabError("Unexpected files in the installed example.") }
  }

  func withModel<T: Sendable>(_ root: URL, maxLoadBytes: Int, admission: ConcurrencyLimiter,
                              _ body: @Sendable (Model) async throws -> T) async throws -> T {
    let directory = try Stage.assemble(metadata, files: open(in: root))
    defer { try? FileManager.default.removeItem(at: directory) }
    return try await Model.withInspected(directory, maxLoadBytes: maxLoadBytes, admission: admission, body)
  }

  func open(in root: URL) throws -> [(URL, String)] {
    try aliases.map { (try $0.value.open(in: root), $0.key) }
  }
}
