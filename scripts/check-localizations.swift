#!/usr/bin/env swift

import Foundation

let fileManager = FileManager.default
let repositoryRoot = URL(fileURLWithPath: fileManager.currentDirectoryPath)
let appRoot = repositoryRoot.appendingPathComponent("Apps/MilkTranscribe/MilkTranscribeApp")
let englishURL = appRoot.appendingPathComponent("en.lproj/Localizable.strings")

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

guard let english = try? String(contentsOf: englishURL, encoding: .utf8) else {
    fail("cannot read \(englishURL.path)")
}

func captures(_ pattern: String, in text: String) -> [String] {
    let expression: NSRegularExpression
    do {
        expression = try NSRegularExpression(
            pattern: pattern, options: [.dotMatchesLineSeparators])
    } catch {
        fail("invalid localization-check regex: \(error)")
    }
    let range = NSRange(text.startIndex..., in: text)
    return expression.matches(in: text, range: range).compactMap { match in
        guard match.numberOfRanges > 1,
            let captureRange = Range(match.range(at: 1), in: text)
        else { return nil }
        return String(text[captureRange])
    }
}

let englishKeys = captures(
    #"(?m)^"((?:\\.|[^"\\])*)"\s*="#,
    in: english)
let keyCounts = Dictionary(grouping: englishKeys, by: { $0 }).mapValues(\.count)
let duplicates = keyCounts.filter { $0.value > 1 }.keys.sorted()
if !duplicates.isEmpty {
    fail("duplicate English localization keys: \(duplicates.joined(separator: ", "))")
}
let keySet = Set(englishKeys)

let localizingPatterns = [
    #"\bString\s*\(\s*localized:\s*"((?:\\.|[^"\\])*)""#,
    #"\b(?:Text|Button|Label|Toggle|Picker|Menu|CommandMenu|Section|ContentUnavailableView|TextField|SecureField|LabeledContent|navigationTitle|navigationSubtitle|help|alert|confirmationDialog|accessibilityLabel|accessibilityValue)\s*\(\s*"((?:\\.|[^"\\])*)""#,
]

guard let enumerator = fileManager.enumerator(
    at: appRoot,
    includingPropertiesForKeys: nil,
    options: [.skipsHiddenFiles])
else {
    fail("cannot enumerate \(appRoot.path)")
}

var missing: [String: String] = [:]
for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
    guard let source = try? String(contentsOf: fileURL, encoding: .utf8) else {
        fail("cannot read \(fileURL.path)")
    }
    for pattern in localizingPatterns {
        for key in captures(pattern, in: source) {
            guard !key.contains(#"\("#),
                key != "•",
                key.unicodeScalars.contains(where: { $0.value > 127 }),
                !keySet.contains(key)
            else { continue }
            missing[key] = fileURL.path.replacingOccurrences(
                of: repositoryRoot.path + "/", with: "")
        }
    }
}

if !missing.isEmpty {
    let details = missing.keys.sorted().map {
        "\"\($0)\" (\(missing[$0]!))"
    }.joined(separator: "\n  ")
    fail("missing English localizations:\n  \(details)")
}

print("Localization coverage passed (\(keySet.count) English keys)")
