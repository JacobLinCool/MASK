import Foundation

/// Stable identifier for a model artifact or embedding space.
///
/// Production identifiers use `<repository>@<immutable revision>`. Moving aliases such as
/// `main` and `latest` are deliberately rejected because they cannot establish comparability
/// between persisted vectors. `legacy` is reserved exclusively for migrated rows whose
/// provenance predates this contract.
public enum ModelIdentifier {
    public static let legacy = "legacy"

    public static func isValid(_ value: String) -> Bool {
        guard value == value.trimmingCharacters(in: .whitespacesAndNewlines) else {
            return false
        }
        guard value.allSatisfy({ !$0.isWhitespace }) else { return false }
        if value == legacy { return true }
        guard let separator = value.lastIndex(of: "@"),
            separator != value.startIndex,
            value.index(after: separator) != value.endIndex
        else {
            return false
        }
        let revision = value[value.index(after: separator)...].lowercased()
        return revision != "main" && revision != "latest"
    }

    public static func requireValid(_ value: String) throws {
        guard isValid(value) else {
            throw MilkTranscribeDataError.invalidModelIdentifier(value)
        }
    }

    /// Validates provenance for a newly produced artifact. `legacy` is accepted
    /// only when decoding rows backfilled by schema migration.
    public static func requireCurrent(_ value: String) throws {
        guard value != legacy, isValid(value) else {
            throw MilkTranscribeDataError.invalidModelIdentifier(value)
        }
    }
}
