import Foundation

enum PeaksDataError: Error, LocalizedError {
    case invalidFormat(URL)

    var errorDescription: String? {
        switch self {
        case .invalidFormat(let url):
            return String(localized: "波形檔格式無效：\(url.lastPathComponent)")
        }
    }
}

/// 波形峰值快取（AudioPreparer 產生：每 512 samples 一對 [min, max] Float32）。
struct PeaksData {
    /// 攤平的 [min0, max0, min1, max1, ...]
    let values: [Float]
    /// 每個 bucket 的秒數（512/16000 = 0.032s）
    static let secondsPerBucket = 512.0 / 16000.0

    var bucketCount: Int { values.count / 2 }

    init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 8, data.count.isMultiple(of: 2 * MemoryLayout<Float>.size) else {
            throw PeaksDataError.invalidFormat(url)
        }
        values = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    /// 把 [startBucket, endBucket) 聚合成一對 min/max。
    func aggregate(from start: Int, to end: Int) -> (min: Float, max: Float) {
        var minValue: Float = 0
        var maxValue: Float = 0
        let clampedStart = Swift.max(0, start)
        let clampedEnd = Swift.min(bucketCount, Swift.max(end, clampedStart + 1))
        // 波形檔可能比 DB 時長短（截斷的複本、備份還原、重備音訊後的舊快取）：
        // 超出範圍一律畫成靜音，與「波形讀不到仍可播放」的降級路徑一致，
        // 不能讓 Range 的 precondition 直接炸掉 app。
        guard clampedStart < clampedEnd else { return (0, 0) }
        for bucket in clampedStart..<clampedEnd {
            minValue = Swift.min(minValue, values[bucket * 2])
            maxValue = Swift.max(maxValue, values[bucket * 2 + 1])
        }
        return (minValue, maxValue)
    }
}
