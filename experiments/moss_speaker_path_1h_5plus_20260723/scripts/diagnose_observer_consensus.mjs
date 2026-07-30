import fs from "node:fs";
import crypto from "node:crypto";
import path from "node:path";

const [rawPath, scorePath, rttmPath, outputPath] = process.argv.slice(2);
if (!rawPath || !scorePath || !rttmPath || !outputPath) {
  throw new Error(
    "usage: node diagnose_observer_consensus.mjs RAW SCORE RTTM OUTPUT",
  );
}
if (fs.existsSync(outputPath)) {
  throw new Error(`append-only output already exists: ${outputPath}`);
}

const raw = JSON.parse(fs.readFileSync(rawPath, "utf8"));
const score = JSON.parse(fs.readFileSync(scorePath, "utf8"));
if (raw.status !== "succeeded") {
  throw new Error("raw inference did not succeed");
}

const duration = 3600;
const step = 0.01;
const frameCount = Math.floor(duration / step);
const pathToReference = score.evaluation.attributionMapping;
const referenceLabels = [
  ...new Set(Object.values(pathToReference)),
].sort();
const referenceIndex = new Map(
  referenceLabels.map((label, index) => [label, index]),
);
const pathIndex = new Map(
  Object.keys(pathToReference)
    .sort()
    .map((label, index) => [label, index]),
);
const mappedReferenceByPathIndex = Object.keys(pathToReference)
  .sort()
  .map((path) => referenceIndex.get(pathToReference[path]) ?? -1);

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
    if (
      nextDistance < priorDistance ||
      (nextDistance === priorDistance &&
        (priorSpeaker < 0 || speaker < priorSpeaker))
    ) {
      result[frame] = speaker;
    } else {
      result[frame] = priorSpeaker;
    }
  }
  for (let frame = start; frame < end; frame += 1) {
    if (result[frame] === -1) {
      result[frame] = previousSpeaker[frame];
    }
  }
  return result;
}

const canonical = nearestFillRange(
  rasterizeTurns(raw.hypothesisTurns),
  0,
  frameCount,
);
const occurrenceSpeaker = raw.pathResolution.speakerIdByOccurrence;
const speakerByTracklet = new Map();
for (
  let index = 0;
  index < raw.pathResolution.speakerIdByTracklet.length;
  index += 2
) {
  const tracklet = raw.pathResolution.speakerIdByTracklet[index];
  speakerByTracklet.set(
    `${tracklet.windowIndex}:${tracklet.localSpeakerLabel}`,
    raw.pathResolution.speakerIdByTracklet[index + 1],
  );
}
const localHypothesisTurns = [];
for (const hypothesis of raw.localPurity.boundaryHypotheses) {
  for (const span of hypothesis.spans) {
    if (span.candidateIdentityIds.length !== 1) continue;
    const match = /^window:(-?\d+):label:(.*)$/.exec(
      span.candidateIdentityIds[0],
    );
    if (!match) continue;
    const speakerId = speakerByTracklet.get(`${match[1]}:${match[2]}`);
    if (!speakerId) continue;
    localHypothesisTurns.push({
      speakerId,
      start: span.source.start,
      end: span.source.end,
    });
  }
}
const localHypothesis = rasterizeTurns(localHypothesisTurns);
const observers = raw.windowTranscripts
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
if (observers.length !== 2) {
  throw new Error(`expected two observers, received ${observers.length}`);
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
  const first = Math.max(0, Math.floor((boundary - 0.125) / step));
  const end = Math.min(frameCount, Math.ceil((boundary + 0.125) / step));
  for (let frame = first; frame < end; frame += 1) {
    scorable[frame] = 0;
  }
}

let scored = 0;
let baselineCorrect = 0;
let consensusPolicyCorrect = 0;
let oracleCorrect = 0;
let oracleWithLocalHypothesisCorrect = 0;
let localHypothesisObserved = 0;
let localHypothesisCorrect = 0;
let consensusChanges = 0;
let beneficialChanges = 0;
let harmfulChanges = 0;
let neutralChanges = 0;
let jointlyObserved = 0;
for (let frame = 0; frame < frameCount; frame += 1) {
  if (!scorable[frame]) continue;
  const mask = referenceMasks[frame];
  if (mask === 0 || (mask & (mask - 1)) !== 0) continue;
  const reference = Math.clz32(mask & -mask) ^ 31;
  scored += 1;
  const canonicalReference =
    mappedReferenceByPathIndex[canonical[frame]] ?? -1;
  const baselineIsCorrect = canonicalReference === reference;
  if (baselineIsCorrect) baselineCorrect += 1;

  const first = observers[0][frame];
  const second = observers[1][frame];
  const bothAgree = first >= 0 && first === second;
  if (first >= 0 && second >= 0) jointlyObserved += 1;
  let selected = canonical[frame];
  if (bothAgree && first !== canonical[frame]) {
    selected = first;
    consensusChanges += 1;
    const selectedReference = mappedReferenceByPathIndex[selected] ?? -1;
    if (!baselineIsCorrect && selectedReference === reference) {
      beneficialChanges += 1;
    } else if (baselineIsCorrect && selectedReference !== reference) {
      harmfulChanges += 1;
    } else {
      neutralChanges += 1;
    }
  }
  const selectedReference =
    mappedReferenceByPathIndex[selected] ?? -1;
  if (selectedReference === reference) consensusPolicyCorrect += 1;
  const candidates = [canonical[frame], first, second];
  if (
    candidates.some(
      (candidate) =>
        candidate >= 0 &&
        mappedReferenceByPathIndex[candidate] === reference,
    )
  ) {
    oracleCorrect += 1;
  }
  const local = localHypothesis[frame];
  if (local >= 0) {
    localHypothesisObserved += 1;
    if (mappedReferenceByPathIndex[local] === reference) {
      localHypothesisCorrect += 1;
    }
  }
  if (
    [...candidates, local].some(
      (candidate) =>
        candidate >= 0 &&
        mappedReferenceByPathIndex[candidate] === reference,
    )
  ) {
    oracleWithLocalHypothesisCorrect += 1;
  }
}

const sha256 = (path) =>
  crypto.createHash("sha256").update(fs.readFileSync(path)).digest("hex");
const result = {
  schemaVersion: 1,
  analysisKind: "exploratory_observer_consensus_diagnostic",
  inferenceRawPath: rawPath,
  inferenceRawSHA256: sha256(rawPath),
  scorePath,
  scoreSHA256: sha256(scorePath),
  referenceRTTMPath: rttmPath,
  referenceRTTMSHA256: sha256(rttmPath),
  frameStepSeconds: step,
  collarSeconds: 0.25,
  scoredFrames: scored,
  jointlyObservedFrames: jointlyObserved,
  baselineAccuracy: baselineCorrect / scored,
  consensusPolicyAccuracy: consensusPolicyCorrect / scored,
  perFrameViewOracleAccuracy: oracleCorrect / scored,
  perFrameViewPlusLocalHypothesisOracleAccuracy:
    oracleWithLocalHypothesisCorrect / scored,
  localHypothesisObservedFrames: localHypothesisObserved,
  localHypothesisConditionalAccuracy:
    localHypothesisObserved > 0
      ? localHypothesisCorrect / localHypothesisObserved
      : null,
  consensusChanges,
  beneficialChanges,
  harmfulChanges,
  neutralChanges,
};
fs.mkdirSync(path.dirname(outputPath), {
  recursive: true,
});
fs.writeFileSync(outputPath, `${JSON.stringify(result, null, 2)}\n`, {
  flag: "wx",
});
console.log(JSON.stringify(result, null, 2));
