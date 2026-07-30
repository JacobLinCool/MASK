import Foundation

/// Compute resources that have independent scheduling capacity.
public enum JobExecutionLane: String, Sendable, Hashable {
    /// Local GPU-backed inference. Exactly one job may use it at a time.
    case localCompute
    /// Remote inference. It can overlap one local-compute job.
    case remoteCompute
}

enum JobSchedulingPolicy {
    /// `location` is a scheduling reservation, not merely a routing preference.
    /// Compound transcription jobs reserve local compute before dispatch when
    /// they will run local identification or post-processing downstream.
    static func transcriptionLane(
        for backend: any TranscriptionBackend,
        requiresLocalDownstream: Bool
    ) -> JobExecutionLane {
        guard !requiresLocalDownstream else {
            return .localCompute
        }
        return backend.location == .remote
            ? .remoteCompute
            : .localCompute
    }
}

public struct ScheduledJob<Job: Sendable>: Sendable {
    public var id: String
    public var value: Job
    public var lane: JobExecutionLane
    /// Jobs mutating one recording remain serialized even across compute lanes.
    public var serializationKey: String?

    public init(
        id: String,
        value: Job,
        lane: JobExecutionLane,
        serializationKey: String? = nil
    ) {
        self.id = id
        self.value = value
        self.lane = lane
        self.serializationKey = serializationKey
    }
}

public struct JobSchedulerSnapshot<Job: Sendable>: Sendable {
    public var active: [ScheduledJob<Job>]
    public var queued: [ScheduledJob<Job>]

    public init(
        active: [ScheduledJob<Job>],
        queued: [ScheduledJob<Job>]
    ) {
        self.active = active
        self.queued = queued
    }
}

/// Resource-aware scheduling policy, independent of pipeline execution.
///
/// Each lane has capacity one. This keeps all local GPU work mutually exclusive
/// while allowing one remote transcription to overlap it. A serialization key
/// prevents concurrent mutations of the same recording across lanes.
public actor JobScheduler<Job: Sendable> {
    private var queued: [ScheduledJob<Job>] = []
    private var activeById: [String: ScheduledJob<Job>] = [:]

    public init() {}

    public func enqueue(
        id: String,
        value: Job,
        lane: JobExecutionLane,
        serializationKey: String? = nil
    ) {
        precondition(
            activeById[id] == nil
                && !queued.contains(where: { $0.id == id }),
            "job ids must be unique")
        queued.append(
            ScheduledJob(
                id: id,
                value: value,
                lane: lane,
                serializationKey: serializationKey))
    }

    /// Claims every currently runnable lane in one policy decision.
    ///
    /// FIFO is preserved among runnable jobs in each lane. A job blocked by a
    /// recording key does not prevent unrelated work from using an idle lane.
    public func dequeueReady() -> [ScheduledJob<Job>] {
        var occupiedLanes = Set(activeById.values.map(\.lane))
        var occupiedKeys = Set(
            activeById.values.compactMap(\.serializationKey))
        var claimed: [ScheduledJob<Job>] = []
        var index = 0

        while index < queued.count {
            let candidate = queued[index]
            let keyIsAvailable =
                candidate.serializationKey.map {
                    !occupiedKeys.contains($0)
                } ?? true
            guard !occupiedLanes.contains(candidate.lane),
                keyIsAvailable
            else {
                index += 1
                continue
            }

            queued.remove(at: index)
            activeById[candidate.id] = candidate
            occupiedLanes.insert(candidate.lane)
            if let key = candidate.serializationKey {
                occupiedKeys.insert(key)
            }
            claimed.append(candidate)
        }
        return claimed
    }

    public func finishActive(id: String) {
        precondition(
            activeById.removeValue(forKey: id) != nil,
            "only an active job can finish")
    }

    @discardableResult
    public func cancelQueued(id: String) -> Bool {
        guard let index = queued.firstIndex(where: { $0.id == id }) else {
            return false
        }
        queued.remove(at: index)
        return true
    }

    public func snapshot() -> JobSchedulerSnapshot<Job> {
        JobSchedulerSnapshot(
            active: activeById.values.sorted { $0.id < $1.id },
            queued: queued)
    }
}
