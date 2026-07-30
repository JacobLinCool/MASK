import Testing

@testable import MilkTranscribeEngine

@Suite("Local inference lane")
struct LocalInferenceLaneTests {
    @Test("cancelled waiter never enters inference or retains the lane")
    func cancelledWaiterIsRemoved() async throws {
        let lane = LocalInferenceLane()
        let first = try await lane.acquire()
        let probe = EntryProbe()
        let waiting = Task {
            let lease = try await lane.acquire()
            await probe.markEntered()
            await lease.release()
        }

        try await Task.sleep(for: .milliseconds(20))
        waiting.cancel()
        await #expect(throws: CancellationError.self) {
            try await waiting.value
        }
        #expect(!(await probe.entered))

        await first.release()
        let next = try await lane.acquire()
        await next.release()
    }

    /// 即時錄音的 turn 會在 `pumpTask.cancel()` 之後才走到 `acquire`：音訊已經被
    /// `finalizeTurn` 從 turnBuffer 抽走，退不回去。lane 空著就必須讓它進場，
    /// 否則那段話會變成一句 `CancellationError` 而消失。
    @Test("cancelled task still enters an idle lane instead of dropping consumed audio")
    func cancelledTaskStillEntersIdleLane() async throws {
        let lane = LocalInferenceLane()
        let probe = EntryProbe()
        let work = Task {
            while !Task.isCancelled { await Task.yield() }
            let lease = try await lane.acquire("moss.live-turn", priority: .interactive)
            await probe.markEntered()
            await lease.release()
        }
        work.cancel()
        try await work.value
        #expect(await probe.entered)

        // 進得去也必須放得掉：後續的取得不能被卡住。
        let next = try await lane.acquire()
        await next.release()
    }
}

private actor EntryProbe {
    private(set) var entered = false

    func markEntered() {
        entered = true
    }
}
