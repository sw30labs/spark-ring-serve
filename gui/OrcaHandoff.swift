import Foundation

/// "Use in Orca": Orca runs Hermes as one of its agents and Hermes reads ~/.hermes/config.yaml,
/// so the button runs the exact "Use in Hermes (Mac)" command wrapped in spark-serve orca,
/// which records the selection in ~/.orca/spark-serve-model.json and opens a Hermes chat in Orca.
enum OrcaFacts {
    static let title = "Use in Orca"
    static func wrap(_ useArguments: [String]) -> [String] {
        ["orca", "--launch", "--json", "--"] + useArguments
    }
    static func help(_ what: String) -> String {
        "Point Hermes on this Mac at " + what + " and open a Hermes chat in Orca on it"
    }
}
