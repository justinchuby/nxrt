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
    case .segment: item.imageTask == .foreground
    case .voice: item.synthesis != nil
    case .decision: item.entailment != nil
    case .art: item.seededNormal != nil
    case .audio: item.ctc != nil || item.speech != nil
    case .captions: item.transducer != nil || item.utterances != nil || item.speech != nil
    case .story, .digits: false
    }
  }

  var files: [HubArtifact]? {
    switch self {
    case .captions: CaptionLab.nano?.files
    case .art: KolamLab.pin.map { [$0] }
    case .voice: Synthesis.pins.map { [$0.model, $0.vocab] }
    case .segment: SegmentLab.pin.map { [$0] }
    case .classify: PhotoLab.pin.map { [$0] }
    case .story: Stories.pins.map { [$0.model, $0.tokenizer] }
    case .decision: Decision.pins.map { [$0.model, $0.tokenizer] }
    case .audio: SpeechLab.pin.map { [$0] }
    case .digits: nil
    }
  }

  var description: String {
    switch self {
    case .captions: "Follow speech in 14 languages with on-device transcription."
    case .art: "Generate a geometric Kolam pattern from a random seed."
    case .voice: "Turn English text into spoken audio."
    case .segment: "Separate the foreground from the background in a photo."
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
