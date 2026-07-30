import Foundation
import MilkTranscribeCore

public struct DiarizationBenchmarkConfig: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var datasetId: String
    public var datasetRevision: String
    public var selectionRule: String
    public var durationSeconds: Double
    public var minimumReferenceSpeakers: Int
    public var frameStepSeconds: Double
    public var collarSeconds: Double
    public var ignoreReferenceOverlap: Bool
    public var primaryMetric: String
    public var successThreshold: Double
    public var audioChannel: Int
    public var audioSampleRate: Int

    public init(
        schemaVersion: Int,
        experimentId: String,
        datasetId: String,
        datasetRevision: String,
        selectionRule: String,
        durationSeconds: Double,
        minimumReferenceSpeakers: Int,
        frameStepSeconds: Double,
        collarSeconds: Double,
        ignoreReferenceOverlap: Bool,
        primaryMetric: String,
        successThreshold: Double,
        audioChannel: Int,
        audioSampleRate: Int
    ) {
        self.schemaVersion = schemaVersion
        self.experimentId = experimentId
        self.datasetId = datasetId
        self.datasetRevision = datasetRevision
        self.selectionRule = selectionRule
        self.durationSeconds = durationSeconds
        self.minimumReferenceSpeakers = minimumReferenceSpeakers
        self.frameStepSeconds = frameStepSeconds
        self.collarSeconds = collarSeconds
        self.ignoreReferenceOverlap = ignoreReferenceOverlap
        self.primaryMetric = primaryMetric
        self.successThreshold = successThreshold
        self.audioChannel = audioChannel
        self.audioSampleRate = audioSampleRate
    }
}

public struct FluidSpeakerRunConfiguration: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var implementation: String
    public var clusteringThreshold: Double
    public var segmentationStepRatio: Double
    public var minSegmentDuration: Double
    public var exclusiveSegments: Bool
    public var oracleSpeakerCount: Int?

    public func validate() throws {
        guard schemaVersion == 1 else {
            throw BenchmarkError.invalidArgument("unsupported engine config schema")
        }
        guard implementation == "FluidSpeakerEngine" else {
            throw BenchmarkError.invalidArgument("unsupported diarization implementation")
        }
        guard clusteringThreshold > 0, clusteringThreshold <= 1 else {
            throw BenchmarkError.invalidArgument("clusteringThreshold must be in (0, 1]")
        }
        guard segmentationStepRatio > 0, segmentationStepRatio <= 1 else {
            throw BenchmarkError.invalidArgument("segmentationStepRatio must be in (0, 1]")
        }
        guard minSegmentDuration >= 0 else {
            throw BenchmarkError.invalidArgument("minSegmentDuration must be non-negative")
        }
        guard oracleSpeakerCount == nil else {
            throw BenchmarkError.invalidArgument("oracle speaker count is forbidden")
        }
    }
}

public struct HybridSpeakerRunConfiguration: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var implementation: String
    public var algorithmVersion: String
    public var oracleSpeakerCount: Int?
    public var usesReferenceRTTMAtInference: Bool
    public var usesAccuracyDependentThreshold: Bool

    public func validate() throws {
        guard schemaVersion == 1,
            implementation == "HybridSpeakerAttributionEngine",
            algorithmVersion == "moss_wespeaker_recording_attribution_v5"
        else {
            throw BenchmarkError.invalidArgument("unsupported attribution architecture config")
        }
        guard oracleSpeakerCount == nil else {
            throw BenchmarkError.invalidArgument("oracle speaker count is forbidden")
        }
        guard !usesReferenceRTTMAtInference else {
            throw BenchmarkError.invalidArgument("reference RTTM at inference is forbidden")
        }
        guard !usesAccuracyDependentThreshold else {
            throw BenchmarkError.invalidArgument("accuracy-dependent threshold is forbidden")
        }
    }
}

public struct EndToEndDiarizerRunConfiguration: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var implementation: String
    public var modelVariant: String
    public var stepMilliseconds: Int
    public var oracleSpeakerCount: Int?
    public var usesReferenceRTTMAtInference: Bool
    public var usesAccuracyDependentThreshold: Bool

    public func validate() throws {
        guard schemaVersion == 1,
            implementation == "LSEENDDiarizer",
            modelVariant == "ami",
            stepMilliseconds == 100
        else {
            throw BenchmarkError.invalidArgument("unsupported end-to-end diarizer config")
        }
        guard oracleSpeakerCount == nil else {
            throw BenchmarkError.invalidArgument("oracle speaker count is forbidden")
        }
        guard !usesReferenceRTTMAtInference else {
            throw BenchmarkError.invalidArgument("reference RTTM at inference is forbidden")
        }
        guard !usesAccuracyDependentThreshold else {
            throw BenchmarkError.invalidArgument("accuracy-dependent threshold is forbidden")
        }
    }
}

public struct RTTMSegment: Codable, Sendable, Equatable {
    public var recordingId: String
    public var speakerId: String
    public var start: Double
    public var end: Double

    public init(recordingId: String, speakerId: String, start: Double, end: Double) {
        self.recordingId = recordingId
        self.speakerId = speakerId
        self.start = start
        self.end = end
    }
}

public struct BenchmarkSelectionSource: Codable, Sendable, Equatable {
    public var rttmPath: String
    public var recordingId: String
    public var referenceSpeakerIds: [String]
    public var annotatedDurationSeconds: Double
    public var compositeOffsetSeconds: Double
}

public struct BenchmarkSelection: Codable, Sendable, Equatable {
    public var experimentId: String
    public var sources: [BenchmarkSelectionSource]
    public var referenceSpeakerIds: [String]
    public var referenceSpeakerCount: Int
    public var combinedAnnotatedSeconds: Double
    public var selectionRule: String
    public var configSHA256: String
    public var selectedAt: String
}

public struct BenchmarkSourceArtifact: Codable, Sendable, Equatable {
    public var recordingId: String
    public var sourceURL: String
    public var annotatedDurationSeconds: Double
    public var audioPath: String
    public var audioSHA256: String
    public var audioByteCount: UInt64
    public var rttmPath: String
    public var rttmSHA256: String
    public var rttmByteCount: UInt64
}

public struct BenchmarkPreparationManifest: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var datasetId: String
    public var datasetRevision: String
    public var configSHA256: String
    public var selectionSHA256: String
    public var generatedAt: String
    public var audioChannel: Int
    public var audioSampleRate: Int
    public var sourceArtifacts: [BenchmarkSourceArtifact]
    public var compositeAudioPath: String
    public var compositeAudioSHA256: String
    public var compositeAudioByteCount: UInt64
    public var compositeAudioDurationSeconds: Double
    public var compositeRTTMPath: String
    public var compositeRTTMSHA256: String
    public var compositeRTTMByteCount: UInt64
    public var preparationCommand: String
    public var ffmpegVersion: String
}

public struct BenchmarkProgress: Codable, Sendable, Equatable {
    public var completed: Int
    public var total: Int
    public var recordedAt: String
}

public struct BenchmarkEnvironment: Codable, Sendable, Equatable {
    public var osVersion: String
    public var architecture: String
    public var processorCount: Int
    public var gitRevision: String?
    public var gitDirty: Bool?
    public var packageResolvedSHA256: String?
    public var fluidAudioVersion: String
}

public struct MossTranscriptRawRecord: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var status: BenchmarkRawRecord.Status
    public var startedAt: String
    public var endedAt: String
    public var configPath: String
    public var configSHA256: String
    public var specSHA256: String?
    public var environment: BenchmarkEnvironment
    public var audioPath: String
    public var audioSHA256: String?
    public var audioDurationSeconds: Double?
    public var modelRepo: String
    public var transcriptionOptions: [String: String]
    public var segments: [MossSegment]
    public var fullText: String
    public var stats: EngineStats?
    public var progress: [BenchmarkProgress]
    public var inferenceWallSeconds: Double?
    public var error: String?
}

/// Append-only, reference-free evidence for one MOSS speaker-path inference.
public struct MossSpeakerPathRawRecord: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var pipelineStage: String
    public var status: BenchmarkRawRecord.Status
    public var startedAt: String
    public var endedAt: String
    public var configPath: String
    public var configSHA256: String
    public var architectureConfigPath: String
    public var architectureConfigSHA256: String
    public var specSHA256: String?
    public var environment: BenchmarkEnvironment
    public var audioPath: String
    public var audioSHA256: String?
    public var audioDurationSeconds: Double?
    public var modelRepo: String
    public var sourceTranscriptPath: String?
    public var sourceTranscriptSHA256: String?
    public var resumeSourcePath: String?
    public var resumeSourceSHA256: String?
    public var reusedMontageTranscriptIds: [String]?
    public var montageCheckpointPaths: [String]?
    public var montageCheckpointSHA256: [String: String]?
    public var windowTranscripts: [MossWindowTranscript]
    public var partialMontageTranscripts: [MossIdentityMontageTranscript]
    public var localPurity: MossLocalLabelPurityResult?
    public var pathProblem: MossSpeakerPathProblem?
    public var pathResolution: MossSpeakerPathResolution?
    public var globalPurity: MossGlobalPathPurityResult?
    public var anchoredContextPath:
        MossAnchoredContextPathResult? = nil
    public var partialAnchoredContextTranscripts:
        [MossAnchoredContextTranscript]? = nil
    public var boundaryResolutionAudits: [MossBoundaryResolutionAudit]?
    public var hypothesisTurns: [DiarizedSpeakerTurn]
    public var progress: [BenchmarkProgress]
    public var inferenceWallSeconds: Double?
    public var error: String?
}

/// Append-only output of one exact observer-context MOSS invocation.
public struct MossObserverWindowRawRecord:
    Codable, Sendable, Equatable
{
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var status: BenchmarkRawRecord.Status
    public var startedAt: String
    public var endedAt: String
    public var configPath: String
    public var configSHA256: String
    public var architectureConfigPath: String
    public var architectureConfigSHA256: String
    public var specSHA256: String?
    public var environment: BenchmarkEnvironment
    public var audioPath: String
    public var audioSHA256: String?
    public var audioDurationSeconds: Double?
    public var modelRepo: String
    public var window: MossContextWindow
    public var transcript: MossWindowTranscript?
    public var inferenceWallSeconds: Double?
    public var error: String?
}

/// Create-once evidence emitted immediately after one MOSS montage completes.
public struct MossMontageCheckpointRecord: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var pipelineStage: String
    public var createdAt: String
    public var configSHA256: String
    public var architectureConfigSHA256: String
    public var audioSHA256: String
    public var sourceTranscriptSHA256: String
    public var transcript: MossIdentityMontageTranscript
}

public struct MossAnchoredContextCheckpointRecord:
    Codable, Sendable, Equatable
{
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var pipelineStage: String
    public var createdAt: String
    public var configSHA256: String
    public var architectureConfigSHA256: String
    public var audioSHA256: String
    public var sourceTranscriptSHA256: String
    public var transcript: MossAnchoredContextTranscript
}

public struct MossSpeakerPathDevelopmentScoreRecord:
    Codable, Sendable, Equatable
{
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var pipelineStage: String
    public var inferenceRawPath: String
    public var inferenceRawSHA256: String
    public var referenceRTTMPath: String
    public var referenceRTTMSHA256: String
    public var referenceAvailableAtInference: Bool
    public var evaluation: AggregateEvaluation
    public var scoredAt: String
}

public struct BenchmarkRawRecord: Codable, Sendable, Equatable {
    public enum Status: String, Codable, Sendable {
        case succeeded
        case failed
    }

    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var status: Status
    public var startedAt: String
    public var endedAt: String
    public var configPath: String
    public var configSHA256: String
    public var engineConfigPath: String?
    public var engineConfigSHA256: String?
    public var specSHA256: String?
    public var environment: BenchmarkEnvironment
    public var audioPath: String
    public var audioSHA256: String?
    public var audioDurationSeconds: Double?
    public var transcriptPath: String?
    public var transcriptSHA256: String?
    public var mossSegmentCount: Int?
    public var rttmPath: String
    public var rttmSHA256: String?
    public var limitSeconds: Double
    public var referenceSegments: [RTTMSegment]
    public var hypothesisTurns: [DiarizedSpeakerTurn]
    public var centroidDimensions: [String: Int]
    public var attributionDiagnostics: SpeakerAttributionDiagnostics?
    public var attributionEvidence: [SpeakerAttributionEvidence]?
    public var attributionTimelineTurns: [DiarizedSpeakerTurn]?
    public var progress: [BenchmarkProgress]
    public var inferenceWallSeconds: Double?
    public var error: String?
    public var engineConfiguration: [String: String]
}

public struct AggregateEvaluation: Codable, Sendable, Equatable {
    public var attributionAccuracy: Double
    public var correctAttributedSeconds: Double
    public var scoredReferenceSeconds: Double
    public var der: Double
    public var confusionSeconds: Double
    public var missedSpeechSeconds: Double
    public var falseAlarmSeconds: Double
    public var referenceSpeakerCount: Int
    public var detectedSpeakerCount: Int
    public var attributionMapping: [String: String]
    public var derMapping: [String: String]
    public var perSpeaker: [SpeakerEvaluation]
}

public struct SpeakerEvaluation: Codable, Sendable, Equatable {
    public var referenceSpeakerId: String
    public var scoredSeconds: Double
    public var correctSeconds: Double
    public var attributionAccuracy: Double
}

public struct CanonicalRun: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var runId: String
    public var attemptId: String
    public var status: BenchmarkRawRecord.Status
    public var audioDurationSeconds: Double?
    public var inferenceWallSeconds: Double?
    public var realTimeFactor: Double?
    public var rawRecordPath: String
    public var error: String?
    public var engineConfigPath: String?
    public var engineConfigSHA256: String?
    public var engineConfiguration: [String: String]?
}

public struct CanonicalMetric: Codable, Sendable, Equatable {
    public var name: String
    public var value: Double
    public var unit: String
    public var threshold: Double?
    public var passed: Bool?
}

public struct CanonicalManifest: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var generatedAt: String
    public var transformationCommand: String
    public var sourceRawPath: String
    public var sourceRawSHA256: String
    public var outputPaths: [String]
    public var outputSHA256: [String: String]
    public var rowCounts: [String: Int]
    public var panelId: String
    public var exclusions: [String]
}

public struct BilingualDiarizationAcceptance: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var metric: String
    public var languages: [String]
    public var minimumExclusiveAccuracy: Double
    public var requiredDurationSeconds: Double
    public var minimumReferenceSpeakers: Int
    public var minimumHoldoutsPerLanguage: Int
    public var attemptsPerRecording: Int
    public var aggregation: String
    public var frameStepSeconds: Double
    public var collarSeconds: Double
    public var ignoreReferenceOverlap: Bool
    public var oracleSpeakerCount: Bool
    public var referenceAvailableAtInference: Bool

    public init(
        schemaVersion: Int,
        experimentId: String,
        metric: String,
        languages: [String],
        minimumExclusiveAccuracy: Double,
        requiredDurationSeconds: Double,
        minimumReferenceSpeakers: Int,
        minimumHoldoutsPerLanguage: Int,
        attemptsPerRecording: Int,
        aggregation: String,
        frameStepSeconds: Double,
        collarSeconds: Double,
        ignoreReferenceOverlap: Bool,
        oracleSpeakerCount: Bool,
        referenceAvailableAtInference: Bool
    ) {
        self.schemaVersion = schemaVersion
        self.experimentId = experimentId
        self.metric = metric
        self.languages = languages
        self.minimumExclusiveAccuracy = minimumExclusiveAccuracy
        self.requiredDurationSeconds = requiredDurationSeconds
        self.minimumReferenceSpeakers = minimumReferenceSpeakers
        self.minimumHoldoutsPerLanguage = minimumHoldoutsPerLanguage
        self.attemptsPerRecording = attemptsPerRecording
        self.aggregation = aggregation
        self.frameStepSeconds = frameStepSeconds
        self.collarSeconds = collarSeconds
        self.ignoreReferenceOverlap = ignoreReferenceOverlap
        self.oracleSpeakerCount = oracleSpeakerCount
        self.referenceAvailableAtInference = referenceAvailableAtInference
    }

    public func validate() throws {
        guard schemaVersion == 1,
            experimentId == "bilingual_speaker_activity_1h_5plus_20260723",
            metric == "mask_speaker_attribution_accuracy_v1",
            Set(languages) == ["zh", "en"],
            minimumExclusiveAccuracy == 0.975,
            requiredDurationSeconds == 3600,
            minimumReferenceSpeakers >= 5,
            minimumHoldoutsPerLanguage >= 3,
            attemptsPerRecording == 1,
            aggregation == "minimum_recording_score",
            frameStepSeconds == 0.01,
            collarSeconds == 0.25,
            ignoreReferenceOverlap,
            !oracleSpeakerCount,
            !referenceAvailableAtInference
        else {
            throw BenchmarkError.invalidArgument("unsupported bilingual acceptance contract")
        }
    }
}

public struct BilingualDiarizationScoreRecord: Codable, Sendable, Equatable {
    public var schemaVersion: Int
    public var experimentId: String
    public var recordingId: String
    public var language: String
    public var metric: String
    public var value: Double
    public var attemptId: String
    public var architectureId: String
    public var modelSHA256: String
    public var recipeSHA256: String
    public var audioPath: String
    public var audioSHA256: String
    public var audioDurationSeconds: Double
    public var inferenceManifestPath: String
    public var inferenceManifestSHA256: String
    public var referenceAvailableAtInference: Bool
    public var referenceRTTMPath: String
    public var referenceRTTMSHA256: String
    public var hypothesisRTTMPath: String
    public var hypothesisRTTMSHA256: String
    public var referenceSpeakerCount: Int
    public var detectedSpeakerCount: Int
    public var der: Double
    public var confusionSeconds: Double
    public var missedSpeechSeconds: Double
    public var falseAlarmSeconds: Double
    public var attributionMapping: [String: String]
    public var scoredAt: String
}
