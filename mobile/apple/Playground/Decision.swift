import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTWorkflow
import SwiftUI

let billingTicket = "I was charged twice. Please refund my money today."
private let technical = "My computer crashes when I open the app."
private let refund = "The customer wants a refund."

struct Decision: Sendable {
  let model: HubArtifact
  let tokenizer: HubArtifact

  static let pins: Decision? = {
    func pin(_ name: String) throws -> HubArtifact {
      guard let url = Bundle.main.url(forResource: name, withExtension: "json") else {
        throw LabError("Missing MobileBERT descriptor. Reinstall Playground.")
      }
      return try HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 32_000_000)
    }
    return try? Decision(model: pin("mnli"), tokenizer: pin("mnli_tokenizer"))
  }()

  func analyze(root: URL, admission: ConcurrencyLimiter, ticket: String, claim: String) async throws -> [String] {
    guard [ticket, claim].allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    else { throw LabError("Enter a ticket and a claim.") }
    let hypotheses = ["This is about a payment.", "This is about a software problem.", "This is about sales."]
    let (routes, support) = try await Stage.withModel("mnli", model.open(in: root), maxLoadBytes: 32_000_000,
                                         admission: admission, sidecar: (tokenizer.open(in: root), "pair.json")) { package in
      let scorer = try await package.prepareEntailment()
      let routes = try await scorer.rank(premise: ticket, hypotheses: hypotheses)
      try Task.checkCancellation()
      let support = try await scorer.compare(premise: ticket, hypothesis: claim)
      return (routes, support)
    }
    try Task.checkCancellation()
    let names = ["Billing", "Technical", "Sales"]
    let teams = routes.indices.map { names[Int($0)] }
    func pct(_ p: Double) -> String { String(format: "%.1f%%", p * 100) }
    return [
      "Suggested team · " + teams[0],
      zip(teams, routes.probabilities).map { $0 + " " + pct(Double($1)) }.joined(separator: " · "),
      "Claim support · " + String(format: "%+.2f", Double(support.entailment - support.contradiction)),
      "Supports \(pct(Double(support.entailment))) · Neutral \(pct(Double(support.neutral))) · Contradicts \(pct(Double(support.contradiction)))",
    ]
  }
}

struct DecisionLab: View {
  let decision: Decision
  let root: URL
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @Binding var ticket: String
  @State private var claim = refund
  @State private var results: [String] = []

  var body: some View {
    Section("Decision · MobileBERT · CPU") {
      TextField("English ticket", text: $ticket, axis: .vertical).accessibilityIdentifier("ticket")
      Button("Switch example") { ticket = ticket == billingTicket ? technical : billingTicket }
      TextField("Claim to check", text: $claim, axis: .vertical)
      Button("Analyze ticket") {
        let input = ticket, statement = claim
        start {
          results = []
          let answer = try await decision.analyze(root: root, admission: admission, ticket: input, claim: statement)
          try Task.checkCancellation()
          if phase != .background && ticket == input && claim == statement { results = answer }
        }
      }
      ForEach(results.indices, id: \.self) { index in
        Text(results[index]).accessibilityIdentifier("decision\(index)")
      }
      Text("Relative team scores always pick a winner. Claim support ranges from −1 to +1. Scores are uncalibrated. No ticket is sent.")
        .font(.footnote)
    }
    .onChange(of: ticket) { _ in results = [] }
    .onChange(of: claim) { _ in results = [] }
    .onChange(of: phase) {
      if $0 == .background { claim = refund; results = [] }
    }
  }
}

struct ClaimLab: View {
  let capability: Model.Descriptor.EntailmentCapability
  let open: () async throws -> URL
  let entry: String?
  let limit: Int
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @State private var premise = ""
  @State private var candidates = ""
  @State private var result = ""

  private var claims: [String] {
    candidates.split(whereSeparator: \.isNewline).map(String.init).filter {
      !$0.trimmingCharacters(in: .whitespaces).isEmpty
    }
  }

  var body: some View {
    let options = claims
    TextField("Premise", text: $premise)
      .accessibilityIdentifier("claimPremise")
    TextField("Claims, one per line", text: $candidates, axis: .vertical)
      .accessibilityIdentifier("claimCandidates")
    Text("Up to 16 claims · \(String(capability.maxUTF8Bytes)) UTF-8 bytes per text · \(String(capability.maxTokens)) tokens per pair")
      .font(.caption).accessibilityIdentifier("claimLimits")
    Button(options.count > 1 ? "Rank claims" : "Check claim") {
      let input = premise
      start {
        result = ""
        let owner = try await Model.inspect(try await open(), maxLoadBytes: limit, admission: admission)
        let answer: String
        do {
          let scorer = try await owner.prepareEntailment(entry: entry)
          answer = try await score(scorer, input, options)
        } catch {
          await owner.close()
          throw error
        }
        await owner.close()
        try Task.checkCancellation()
        if phase != .background && input == premise && options == claims { result = answer }
      }
    }
    .disabled(premise.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
              !(1...16).contains(options.count) ||
              ([premise] + options).contains { UInt64($0.utf8.count) > capability.maxUTF8Bytes })
    if !result.isEmpty {
      Text(result).accessibilityIdentifier("claimResult")
    }
    Text(options.count > 1 ? "Relative scores only compare these alternatives." : "Scores are uncalibrated.")
      .font(.footnote)
      .onChange(of: premise) { _ in result = "" }
      .onChange(of: candidates) { _ in result = "" }
      .onChange(of: phase) {
        if $0 == .background { premise = ""; candidates = ""; result = "" }
      }
  }

  private func score(_ scorer: EntailmentModel, _ input: String, _ options: [String]) async throws -> String {
    func pct(_ p: Float) -> String { String(format: "%.1f%%", Double(p) * 100) }
    if options.count == 1 {
      let scores = try await scorer.compare(premise: input, hypothesis: options[0])
      return "Supports \(pct(scores.entailment)) · Neutral \(pct(scores.neutral)) · Contradicts \(pct(scores.contradiction))"
    }
    let ranked = try await scorer.rank(premise: input, hypotheses: options)
    return zip(ranked.indices, ranked.probabilities).map { index, probability in
      pct(probability) + " · " + options[Int(index)]
    }.joined(separator: "\n")
  }
}
