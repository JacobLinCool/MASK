import fs from "node:fs";
import crypto from "node:crypto";
import path from "node:path";

const [
  baselineRawPath,
  globalRawPath,
  baselineScorePath,
  rttmPath,
  outputPath,
] = process.argv.slice(2);
if (
  !baselineRawPath ||
  !globalRawPath ||
  !baselineScorePath ||
  !rttmPath ||
  !outputPath
) {
  throw new Error(
    "usage: node diagnose_evidence_oracle.mjs " +
      "BASELINE_RAW GLOBAL_RAW BASELINE_SCORE RTTM OUTPUT",
  );
}
if (fs.existsSync(outputPath)) {
  throw new Error(`append-only output already exists: ${outputPath}`);
}

const baselineRaw = JSON.parse(fs.readFileSync(baselineRawPath, "utf8"));
const globalRaw = JSON.parse(fs.readFileSync(globalRawPath, "utf8"));
const baselineScore = JSON.parse(
  fs.readFileSync(baselineScorePath, "utf8"),
);
if (
  baselineRaw.status !== "succeeded" ||
  globalRaw.status !== "succeeded"
) {
  throw new Error("raw inference did not succeed");
}

const duration = 3600;
const step = 0.01;
const frameCount = Math.floor(duration / step);
const pathToReference = baselineScore.evaluation.attributionMapping;
const paths = Object.keys(pathToReference).sort();
const pathIndex = new Map(paths.map((label, index) => [label, index]));
const referenceLabels = [...new Set(Object.values(pathToReference))].sort();
const referenceIndex = new Map(
  referenceLabels.map((label, index) => [label, index]),
);
const mappedReferenceByPathIndex = paths.map(
  (speakerPath) =>
    referenceIndex.get(pathToReference[speakerPath]) ?? -1,
);

function frameRange(start, end) {
  const first = Math.max(0, Math.ceil(start / step - 0.5));
  const endExclusive = Math.min(
    frameCount,
    Math.ceil(end / step - 0.5),
  );
  return [first, endExclusive];
}

function rasterizeTurns(turns) {
  const result = new Int16Array(frameCount);
  result.fill(-1);
  for (const turn of turns) {
    const speaker = pathIndex.get(turn.speakerId);
    if (speaker === undefined) continue;
    const [first, end] = frameRange(turn.start, turn.end);
    for (let frame = first; frame < end; frame += 1) {
      result[frame] =
        result[frame] === -1
          ? speaker
          : Math.min(result[frame], speaker);
    }
  }
  return result;
}

function nearestFillRange(labels, start, end) {
  const result = new Int16Array(labels);
  const previousSpeaker = new Int16Array(frameCount);
  const previousDistance = new Int32Array(frameCount);
  previousSpeaker.fill(-1);
  previousDistance.fill(2 ** 30);
  let speaker = -1;
  let speakerFrame = -1;
  for (let frame = start; frame < end; frame += 1) {
    if (labels[frame] >= 0) {
      speaker = labels[frame];
      speakerFrame = frame;
    }
    if (speaker >= 0) {
      previousSpeaker[frame] = speaker;
      previousDistance[frame] = frame - speakerFrame;
    }
  }
  speaker = -1;
  speakerFrame = frameCount;
  for (let frame = end - 1; frame >= start; frame -= 1) {
    if (labels[frame] >= 0) {
      speaker = labels[frame];
      speakerFrame = frame;
    }
    if (labels[frame] !== -1 || speaker < 0) continue;
    const nextDistance = speakerFrame - frame;
    const priorDistance = previousDistance[frame];
    const priorSpeaker = previousSpeaker[frame];
    result[frame] =
      nextDistance < priorDistance ||
      (nextDistance === priorDistance &&
        (priorSpeaker < 0 || speaker < priorSpeaker))
        ? speaker
        : priorSpeaker;
  }
  for (let frame = start; frame < end; frame += 1) {
    if (result[frame] === -1) result[frame] = previousSpeaker[frame];
  }
  return result;
}

function addLabelToMasks(masks, speakerId, start, end) {
  const speaker = pathIndex.get(speakerId);
  if (speaker === undefined) return;
  const [first, endExclusive] = frameRange(start, end);
  for (let frame = first; frame < endExclusive; frame += 1) {
    masks[frame] |= 1 << speaker;
  }
}

const baseline = nearestFillRange(
  rasterizeTurns(baselineRaw.hypothesisTurns),
  0,
  frameCount,
);
const occurrenceSpeaker =
  baselineRaw.pathResolution.speakerIdByOccurrence;
const observerLabels = baselineRaw.windowTranscripts
  .filter((transcript) => transcript.window.role === "observer")
  .sort((left, right) => left.window.index - right.window.index)
  .map((transcript) => {
    const turns = transcript.occurrences.map((occurrence) => ({
      speakerId: occurrenceSpeaker[occurrence.id],
      start: occurrence.start,
      end: occurrence.end,
    }));
    const labels = rasterizeTurns(turns);
    const [start] = frameRange(transcript.window.context.start, duration);
    const [, end] = frameRange(0, transcript.window.context.end);
    return nearestFillRange(labels, start, end);
  });
if (observerLabels.length !== 2) {
  throw new Error(`expected two observers, got ${observerLabels.length}`);
}

const speakerByTracklet = new Map();
for (
  let index = 0;
  index < baselineRaw.pathResolution.speakerIdByTracklet.length;
  index += 2
) {
  const tracklet =
    baselineRaw.pathResolution.speakerIdByTracklet[index];
  speakerByTracklet.set(
    `${tracklet.windowIndex}:${tracklet.localSpeakerLabel}`,
    baselineRaw.pathResolution.speakerIdByTracklet[index + 1],
  );
}
const localMasks = new Uint32Array(frameCount);
for (const hypothesis of baselineRaw.localPurity.boundaryHypotheses) {
  for (const span of hypothesis.spans) {
    for (const identityId of span.candidateIdentityIds) {
      const match = /^window:(-?\d+):label:(.*)$/.exec(identityId);
      if (!match) continue;
      const speakerId = speakerByTracklet.get(
        `${match[1]}:${match[2]}`,
      );
      if (speakerId) {
        addLabelToMasks(
          localMasks,
          speakerId,
          span.source.start,
          span.source.end,
        );
      }
    }
  }
}

const globalMasks = new Uint32Array(frameCount);
const pathEvidenceTranscripts = globalRaw.anchoredContextPath
  ? globalRaw.anchoredContextPath.transcripts.map((transcript) => ({
      anchors: transcript.anchorItems,
      targets: transcript.targetOccurrences.map((target) => ({
        id: target.id,
        source: { start: target.start, end: target.end },
      })),
      anchorLabelById: transcript.localLabelByAnchorItemId,
      targetLabelById: transcript.localLabelByTargetOccurrenceId,
    }))
  : globalRaw.globalPurity.montageTranscripts.map((transcript) => ({
      anchors: transcript.items.filter((item) => item.role === "anchor"),
      targets: transcript.items.filter(
        (item) => item.role === "heldOutOccurrence",
      ),
      anchorLabelById: transcript.localLabelByItemId,
      targetLabelById: transcript.localLabelByItemId,
    }));
for (const transcript of pathEvidenceTranscripts) {
  const countsByPath = new Map();
  for (const anchor of transcript.anchors) {
    const label = transcript.anchorLabelById[anchor.id];
    if (!label) continue;
    const counts = countsByPath.get(anchor.expectedIdentityId) ?? new Map();
    counts.set(label, (counts.get(label) ?? 0) + 1);
    countsByPath.set(anchor.expectedIdentityId, counts);
  }
  const pathByLabel = new Map();
  for (const [speakerPath, counts] of countsByPath) {
    const ranked = [...counts.entries()].sort(
      (left, right) =>
        right[1] - left[1] || left[0].localeCompare(right[0]),
    );
    if (
      ranked.length > 1 &&
      ranked[0][1] === ranked[1][1]
    ) {
      continue;
    }
    const label = ranked[0]?.[0];
    if (!label) continue;
    const candidates = pathByLabel.get(label) ?? [];
    candidates.push(speakerPath);
    pathByLabel.set(label, candidates);
  }
  for (const target of transcript.targets) {
    const label = transcript.targetLabelById[target.id];
    if (!label) continue;
    for (const candidate of pathByLabel.get(label) ?? []) {
      addLabelToMasks(
        globalMasks,
        candidate,
        target.source.start,
        target.source.end,
      );
    }
  }
}

const referenceMasks = new Uint32Array(frameCount);
const boundaries = [];
for (const line of fs.readFileSync(rttmPath, "utf8").split(/\r?\n/)) {
  if (!line.trim() || line.trim().startsWith("#")) continue;
  const fields = line.trim().split(/\s+/);
  if (fields[0] !== "SPEAKER") continue;
  const start = Number(fields[3]);
  const end = start + Number(fields[4]);
  const speaker = referenceIndex.get(fields[7]);
  if (speaker === undefined) continue;
  const [first, endExclusive] = frameRange(start, end);
  for (let frame = first; frame < endExclusive; frame += 1) {
    referenceMasks[frame] |= 1 << speaker;
  }
  boundaries.push(start, end);
}
const scorable = new Uint8Array(frameCount);
scorable.fill(1);
for (const boundary of boundaries) {
  const first = Math.max(
    0,
    Math.floor((boundary - 0.125) / step),
  );
  const end = Math.min(
    frameCount,
    Math.ceil((boundary + 0.125) / step),
  );
  for (let frame = first; frame < end; frame += 1) {
    scorable[frame] = 0;
  }
}

function candidateIsCorrect(candidateMask, reference) {
  for (let speaker = 0; speaker < paths.length; speaker += 1) {
    if (
      (candidateMask & (1 << speaker)) !== 0 &&
      mappedReferenceByPathIndex[speaker] === reference
    ) {
      return true;
    }
  }
  return false;
}

let scoredFrames = 0;
let baselineCorrectFrames = 0;
let baselineAndGlobalOracleCorrectFrames = 0;
let sourceViewsOracleCorrectFrames = 0;
let sourceViewsAndGlobalOracleCorrectFrames = 0;
let sourceAndLocalOracleCorrectFrames = 0;
let allEvidenceOracleCorrectFrames = 0;
let globalEvidenceObservedFrames = 0;
let globalEvidenceCorrectFrames = 0;
for (let frame = 0; frame < frameCount; frame += 1) {
  if (!scorable[frame]) continue;
  const mask = referenceMasks[frame];
  if (mask === 0 || (mask & (mask - 1)) !== 0) continue;
  const reference = Math.clz32(mask & -mask) ^ 31;
  scoredFrames += 1;
  const baselineSpeaker = baseline[frame];
  const baselineIsCorrect =
    baselineSpeaker >= 0 &&
    mappedReferenceByPathIndex[baselineSpeaker] === reference;
  if (baselineIsCorrect) baselineCorrectFrames += 1;

  let sourceMask =
    baselineSpeaker >= 0 ? 1 << baselineSpeaker : 0;
  for (const observer of observerLabels) {
    if (observer[frame] >= 0) sourceMask |= 1 << observer[frame];
  }
  const sourceAndLocalMask = sourceMask | localMasks[frame];
  if (candidateIsCorrect(sourceMask, reference)) {
    sourceViewsOracleCorrectFrames += 1;
  }
  if (candidateIsCorrect(sourceAndLocalMask, reference)) {
    sourceAndLocalOracleCorrectFrames += 1;
  }
  if (globalMasks[frame] !== 0) {
    globalEvidenceObservedFrames += 1;
    if (candidateIsCorrect(globalMasks[frame], reference)) {
      globalEvidenceCorrectFrames += 1;
    }
  }
  if (
    candidateIsCorrect(
      (baselineSpeaker >= 0 ? 1 << baselineSpeaker : 0)
        | globalMasks[frame],
      reference,
    )
  ) {
    baselineAndGlobalOracleCorrectFrames += 1;
  }
  if (
    candidateIsCorrect(sourceMask | globalMasks[frame], reference)
  ) {
    sourceViewsAndGlobalOracleCorrectFrames += 1;
  }
  if (
    candidateIsCorrect(
      sourceAndLocalMask | globalMasks[frame],
      reference,
    )
  ) {
    allEvidenceOracleCorrectFrames += 1;
  }
}

const sha256 = (filePath) =>
  crypto
    .createHash("sha256")
    .update(fs.readFileSync(filePath))
    .digest("hex");
const result = {
  schemaVersion: 1,
  analysisKind: globalRaw.anchoredContextPath
    ? "exploratory_anchored_context_all_evidence_oracle_diagnostic"
    : "exploratory_all_evidence_oracle_diagnostic",
  baselineRawPath,
  baselineRawSHA256: sha256(baselineRawPath),
  globalRawPath,
  globalRawSHA256: sha256(globalRawPath),
  baselineScorePath,
  baselineScoreSHA256: sha256(baselineScorePath),
  referenceRTTMPath: rttmPath,
  referenceRTTMSHA256: sha256(rttmPath),
  frameStepSeconds: step,
  collarSeconds: 0.25,
  scoredFrames,
  baselineAccuracy: baselineCorrectFrames / scoredFrames,
  baselineAndGlobalEvidenceOracleAccuracy:
    baselineAndGlobalOracleCorrectFrames / scoredFrames,
  sourceViewsOracleAccuracy:
    sourceViewsOracleCorrectFrames / scoredFrames,
  sourceViewsAndGlobalEvidenceOracleAccuracy:
    sourceViewsAndGlobalOracleCorrectFrames / scoredFrames,
  sourceAndLocalHypothesisOracleAccuracy:
    sourceAndLocalOracleCorrectFrames / scoredFrames,
  globalEvidenceObservedFrames,
  globalEvidenceConditionalAccuracy:
    globalEvidenceCorrectFrames / globalEvidenceObservedFrames,
  allExistingEvidenceOracleAccuracy:
    allEvidenceOracleCorrectFrames / scoredFrames,
};

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, `${JSON.stringify(result, null, 2)}\n`, {
  flag: "wx",
});
console.log(JSON.stringify(result, null, 2));
