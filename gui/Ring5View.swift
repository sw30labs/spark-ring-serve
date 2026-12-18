import AppKit
import SwiftUI

struct Ring5Card: Identifiable, Hashable {
    let id: String
    let name: String
    let status: String
    let statusTone: String
    let architecture: String
    let transport: String
    let footprint: String
    let context: String
    let tokS: String?
    let tokSReference: String?
    let tokPerJoule: String
    let startHelp: String
    let handoffHelp: String
    let source: String
    let notes: String
}

enum Ring5Facts {
    static let sparkRingURL = "http://192.168.86.36:8790"
    static let poolTitle = "5-Node Hybrid RoCE v2 Ring"
    static let poolSummary = "1,024 GB total · 976 GB GPU-usable · 4 × DGX Spark (200G CX-7) + Mac Studio M3 Ultra (2 × 40G CX-5 MCDMA)"
    static let startLabel = "Start"
    static let stopLabel = "Stop"
    static let hermesLabel = "Use in Hermes"
    static let orcaLabel = OrcaFacts.title

    static let cards: [Ring5Card] = [
        Ring5Card(
            id: "qwen38-flash-next-mcdma",
            name: "Qwen3.8-Flash-Next (Disaggregated)",
            status: "Hardware-Validated",
            statusTone: "green",
            architecture: "qwen4_exp · Hybrid GDN + QSA + PLE + MTP",
            transport: "Spark vLLM MCDMAKVConnector (kv_producer) → mcdma-rpcd (40G CX-5) → Studio oMLX",
            footprint: "Spark prefill + Studio decode (requires jundot/omlx#3869 feat/remote-prefill-hybrid)",
            context: "262k–1M ctx",
            tokS: "52–77 tok/s prose · up to 106 tok/s code (MTP)",
            tokSReference: nil,
            tokPerJoule: "unmeasured",
            startHelp: "Launch via mcdma-rpcd + Spark vLLM MCDMAKVConnector + Studio oMLX remote-prefill branch (see spark-ring Workloads tab).",
            handoffHelp: "Start the disaggregated Studio oMLX endpoint first, then hand it to Hermes or Orca.",
            source: "~/REPOS/MCDMA/docs/disaggregated-qwen38-flash-next.md · docs/kv-handoff.md:43-44",
            notes: "~3× faster prefill on Spark than Studio. Refuses sliding-window attention and fp8 KV caches."
        ),
        Ring5Card(
            id: "qwen4-35b-a3b-ring",
            name: "Qwen4-35B-A3B (Hybrid Ring Candidate)",
            status: "Cleanest Ring Match",
            statusTone: "blue",
            architecture: "qwen4_moe · 35B + 20.5B PLE + MTP (~3–3.8B active)",
            transport: "Single Spark vLLM prefill → mcdma-rpcd → Studio oMLX (pending qwen4_moe connector support)",
            footprint: "60.2 GB FP8 / 113.6 GB BF16 (fits 1 Spark + Mac Studio)",
            context: "1M ctx",
            tokS: nil,
            tokSReference: nil,
            tokPerJoule: "unmeasured",
            startHelp: "Awaiting MCDMAKVConnector qwen4_moe support (bf16 KV). Qwen4-Flash is unreleased as of Dec 17, 2026.",
            handoffHelp: "Use the Mac-Studio tab for standalone Qwen4-35B-A3B until qwen4_moe ring handoff lands.",
            source: "Qwen/Qwen4-35B-A3B (Dec 4, 2026, Apache-2.0) · HF Qwen4 tracker",
            notes: "Exact same 10×(3 GDN + 1 QSA) + PLE + MTP structure as Qwen3.8-Flash-Next. Qwen4-Flash should drop into the same path once released."
        ),
        Ring5Card(
            id: "deepseek-v41-flash-1214-ring",
            name: "DeepSeek-V4.1-Flash-1214",
            status: "Needs CSA2/SWA Extension",
            statusTone: "orange",
            architecture: "deepseek_v41 · 763B total (552B + 196B Engram + 14B MTP) · 8B/16B active",
            transport: "Studio oMLX standalone today · MCDMA KV handoff blocked by CSA2 + sliding_window: 128",
            footprint: "204.1 GiB resident (oQ2.5h-ngram-mtp) or oQ4e-ngram-mtp w/ SSD Engram offload",
            context: "1M ctx",
            tokS: nil,
            tokSReference: nil,
            tokPerJoule: "unmeasured",
            startHelp: "MCDMAKVConnector refuses sliding-window attention and fp8/fp4 KV (docs/kv-handoff.md:43-44). Run standalone on Studio oMLX or closed 4-Spark ring.",
            handoffHelp: "Not running on the 5-node ring yet; launch standalone in oMLX or on the closed 4-Spark ring.",
            source: "deepseek-ai/DeepSeek-V4.1-Flash-1214 (Dec 14, 2026, MIT) · Jundot/oQ2.5h-ngram-mtp",
            notes: "Fits memory on both sides, but cross-layer encoder→decoder CSA2 + SWA (128) needs custom connector + oMLX work."
        ),
        Ring5Card(
            id: "amazon-ergo-1t-ring",
            name: "Amazon Ergo (1.1T / 55B active)",
            status: "Single-Studio 3-bit / Future Hybrid PP",
            statusTone: "purple",
            architecture: "1.1T MoE (256 experts, top-8 + 1 shared) + 3.2B Ergo-dspark",
            transport: "Standalone 3-bit mlx-vlm on Studio (stops :8000 oMLX) · Future CUDA→Mac PP via jundot/omlx#3869",
            footprint: "626 GB MXFP4 (no Metal+CUDA TP/EP yet) · 3-bit ~440.7 GiB (~451 GiB w/ DSpark) on 512 GB Studio",
            context: "1M ctx",
            tokS: nil,
            tokSReference: "M3 Ultra unmeasured (ref: ~16.7 tok/s solo / 23–25 tok/s w/ DSpark on M5 Ultra, BioTeam)",
            tokPerJoule: "unmeasured",
            startHelp: "626 GB MXFP4 cannot span Metal + CUDA out of the box; 3-bit single-Studio requires stopping live oMLX (:8000).",
            handoffHelp: "Not launched automatically to protect live oMLX (:8000).",
            source: "Amazon-FMR/Ergo (Dec 1, 2026) · BioTeam mlx-vlm + DSpark · jundot/omlx#3869",
            notes: "No cross-vendor Metal+CUDA tensor/expert parallelism yet. Pipeline handoff over mcdma-rpcd is the future path for 626 GB MXFP4."
        ),
    ]

    static func speedLine(_ card: Ring5Card) -> String {
        if let measured = card.tokS, !measured.isEmpty { return measured }
        if let ref = card.tokSReference, !ref.isEmpty { return ref }
        return "tok/s: unmeasured"
    }

    static func jouleLine(_ card: Ring5Card) -> String {
        "tok/J: \(card.tokPerJoule)"
    }
}

struct Ring5View: View {
    private let columns = [
        GridItem(.flexible(minimum: 320), spacing: 12),
        GridItem(.flexible(minimum: 320), spacing: 12),
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(Ring5Facts.poolTitle)
                            .font(.headline)
                        Text(Ring5Facts.poolSummary)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button {
                        if let url = URL(string: Ring5Facts.sparkRingURL) {
                            NSWorkspace.shared.open(url)
                        }
                    } label: {
                        Label("Open spark-ring (:8790)", systemImage: "network")
                    }
                    .buttonStyle(.borderedProminent)
                    .help("Open the live spark-ring topology, fleet health, and MCDMA benchmark dashboard at \(Ring5Facts.sparkRingURL)")
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: 8)
                        .fill(Color(nsColor: .controlBackgroundColor))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(Color.gray.opacity(0.2), lineWidth: 1)
                )

                LazyVGrid(columns: columns, alignment: .leading, spacing: 12) {
                    ForEach(Ring5Facts.cards) { card in
                        Ring5ModelCard(card: card)
                    }
                }
            }
            .padding(2)
        }
    }
}

private struct Ring5ModelCard: View {
    let card: Ring5Card

    private var toneColor: Color {
        switch card.statusTone {
        case "green": return .green
        case "blue": return .blue
        case "orange": return .orange
        default: return .purple
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(card.name)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(2)
                Spacer(minLength: 4)
                Text(card.status)
                    .font(.caption2.weight(.semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(toneColor.opacity(0.16)))
                    .foregroundStyle(toneColor)
            }

            Text(card.architecture)
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack(spacing: 6) {
                Text(card.context)
                    .font(.caption2)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.gray.opacity(0.14)))
                Text(Ring5Facts.speedLine(card))
                    .font(.caption2.weight(.medium))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(card.tokS != nil ? Color.green.opacity(0.14) : Color.gray.opacity(0.12)))
                    .foregroundStyle(card.tokS != nil ? Color(red: 0.15, green: 0.45, blue: 0.15) : Color.secondary)
                    .lineLimit(2)
            }

            HStack(spacing: 4) {
                Image(systemName: "bolt.fill")
                    .font(.system(size: 8, weight: .bold))
                Text(Ring5Facts.jouleLine(card))
            }
            .font(.caption2)
            .foregroundStyle(.secondary)

            Text("Footprint: \(card.footprint)")
                .font(.caption2)
                .foregroundStyle(.secondary)

            Text("Transport: \(card.transport)")
                .font(.caption2)
                .foregroundStyle(.secondary)

            Text(card.notes)
                .font(.caption2)
                .foregroundStyle(.tertiary)

            Text("Source: \(card.source)")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .lineLimit(2)

            Spacer(minLength: 4)

            HStack(spacing: 6) {
                Button(Ring5Facts.startLabel) {}
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(true)
                    .help(card.startHelp)

                Button(Ring5Facts.stopLabel) {}
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(true)
                    .help("No active 5-node ring server for \(card.name)")

                Spacer(minLength: 2)

                Button(Ring5Facts.hermesLabel) {}
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(true)
                    .help(card.handoffHelp)

                Button(Ring5Facts.orcaLabel) {}
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(true)
                    .help(card.handoffHelp)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, minHeight: 255, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 8)
                .fill(Color(nsColor: .controlBackgroundColor))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(Color.gray.opacity(0.22), lineWidth: 1)
        )
    }
}
