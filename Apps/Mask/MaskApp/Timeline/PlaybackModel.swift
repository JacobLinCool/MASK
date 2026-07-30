import AVFoundation
import Foundation
import Observation

/// 音訊播放：AVAudioPlayer ＋ 30fps currentTime 更新（只動一個屬性讓 SwiftUI diff 最小）。
@MainActor
@Observable
final class PlaybackModel {
    private var player: AVAudioPlayer?
    private var timer: Timer?

    var currentTime: Double = 0
    var isPlaying = false
    var duration: Double = 0

    func load(url: URL) throws {
        stop()
        let player = try AVAudioPlayer(contentsOf: url)
        self.player = player
        duration = player.duration
        currentTime = 0
    }

    func togglePlayback() {
        guard let player else { return }
        if player.isPlaying {
            player.pause()
            isPlaying = false
            stopTimer()
        } else {
            player.play()
            isPlaying = true
            startTimer()
        }
    }

    func seek(to time: Double) {
        guard let player else { return }
        player.currentTime = max(0, min(time, duration))
        currentTime = player.currentTime
    }

    func stop() {
        player?.stop()
        player = nil
        isPlaying = false
        currentTime = 0
        duration = 0
        stopTimer()
    }

    private func startTimer() {
        stopTimer()
        let timer = Timer(timeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let player = self.player else { return }
                self.currentTime = player.currentTime
                if !player.isPlaying, self.isPlaying {
                    self.isPlaying = false
                    self.stopTimer()
                }
            }
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }

    private func stopTimer() {
        timer?.invalidate()
        timer = nil
    }
}
