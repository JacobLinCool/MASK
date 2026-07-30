import fs from "node:fs";
import crypto from "node:crypto";
import path from "node:path";

const [baselineScorePath, rawPath, scorePath, rttmPath, outputPath] =
  process.argv.slice(2);
if (
  !baselineScorePath ||
  !rawPath ||
  !scorePath ||
  !rttmPath ||
  !outputPath
) {
  throw new Error(
    "usage: node diagnose_global_reassignments.mjs " +
      "BASELINE_SCORE RAW SCORE RTTM OUTPUT",
  );
}
if (fs.existsSync(outputPath)) {
  throw new Error(`append-only output already exists: ${outputPath}`);
}

const baselineScore = JSON.parse(
  fs.readFileSync(baselineScorePath, "utf8"),
);
const raw = JSON.parse(fs.readFileSync(rawPath, "utf8"));
const score = JSON.parse(fs.readFileSync(scorePath, "utf8"));
if (raw.status !== "succeeded") {
  throw new Error("raw inference did not succeed");
}
const reassignmentEvidence =
  raw.anchoredContextPath ?? raw.globalPurity;
const evidenceKind = raw.anchoredContextPath
  ? "anchored_context_path"
  : "global_path_audit";
if (!reassignmentEvidence) {
  throw new Error("raw inference has no path reassignment evidence");
}

const baselineMapping = baselineScore.evaluation.attributionMapping;
const resolvedMapping = score.evaluation.attributionMapping;
if (JSON.stringify(baselineMapping) !== JSON.stringify(resolvedMapping)) {
  throw new Error("baseline and resolved attribution mappings differ");
}

const duration = 3600;
const step = 0.01;
const frameCount = Math.floor(duration / step);
const referenceLabels = [...new Set(Object.values(resolvedMapping))].sort();
const referenceIndex = new Map(
  referenceLabels.map((label, index) => [label, index]),
);

function frameRange(start, end) {
  const first = Math.max(0, Math.ceil(start / step - 0.5));
  const endExclusive = Math.min(
    frameCount,
    Math.ceil(end / step - 0.5),
  );
  return [first, endExclusive];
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

const occurrenceById = new Map(
  raw.pathProblem.occurrences.map((occurrence) => [
    occurrence.id,
    occurrence,
  ]),
);
const transitionGroups = new Map();
const occurrenceDiagnostics = [];
let beneficialReassignments = 0;
let harmfulReassignments = 0;
let neutralReassignments = 0;
let beneficialFrames = 0;
let harmfulFrames = 0;
let neutralFrames = 0;
for (const audit of reassignmentEvidence.audits) {
  if (audit.disposition !== "globalPathReassigned") continue;
  const occurrence = occurrenceById.get(audit.occurrenceId);
  if (!occurrence) {
    throw new Error(`missing occurrence: ${audit.occurrenceId}`);
  }
  const claimedReference = referenceIndex.get(
    resolvedMapping[audit.claimedSpeakerId],
  );
  const resolvedReference = referenceIndex.get(
    resolvedMapping[audit.resolvedSpeakerId],
  );
  if (claimedReference === undefined || resolvedReference === undefined) {
    throw new Error(`missing path mapping: ${audit.occurrenceId}`);
  }
  const [first, end] = frameRange(occurrence.start, occurrence.end);
  let scoredFrames = 0;
  let claimedCorrectFrames = 0;
  let resolvedCorrectFrames = 0;
  for (let frame = first; frame < end; frame += 1) {
    if (!scorable[frame]) continue;
    const mask = referenceMasks[frame];
    if (mask === 0 || (mask & (mask - 1)) !== 0) continue;
    scoredFrames += 1;
    const reference = Math.clz32(mask & -mask) ^ 31;
    if (claimedReference === reference) claimedCorrectFrames += 1;
    if (resolvedReference === reference) resolvedCorrectFrames += 1;
  }
  const deltaFrames = resolvedCorrectFrames - claimedCorrectFrames;
  let disposition;
  if (deltaFrames > 0) {
    disposition = "beneficial";
    beneficialReassignments += 1;
    beneficialFrames += deltaFrames;
  } else if (deltaFrames < 0) {
    disposition = "harmful";
    harmfulReassignments += 1;
    harmfulFrames += -deltaFrames;
  } else {
    disposition = "neutral";
    neutralReassignments += 1;
    neutralFrames += scoredFrames;
  }
  const transition =
    `${audit.claimedSpeakerId}->${audit.resolvedSpeakerId}`;
  const group = transitionGroups.get(transition) ?? {
    transition,
    claimedSpeakerId: audit.claimedSpeakerId,
    resolvedSpeakerId: audit.resolvedSpeakerId,
    count: 0,
    beneficial: 0,
    harmful: 0,
    neutral: 0,
    scoredFrames: 0,
    netDeltaFrames: 0,
  };
  group.count += 1;
  group[disposition] += 1;
  group.scoredFrames += scoredFrames;
  group.netDeltaFrames += deltaFrames;
  transitionGroups.set(transition, group);
  occurrenceDiagnostics.push({
    occurrenceId: audit.occurrenceId,
    start: occurrence.start,
    end: occurrence.end,
    durationSeconds: occurrence.end - occurrence.start,
    claimedSpeakerId: audit.claimedSpeakerId,
    resolvedSpeakerId: audit.resolvedSpeakerId,
    disposition,
    scoredFrames,
    claimedCorrectFrames,
    resolvedCorrectFrames,
    deltaFrames,
  });
}

const scoredFrames = Math.round(
  score.evaluation.scoredReferenceSeconds / step,
);
const baselineCorrectFrames = Math.round(
  baselineScore.evaluation.correctAttributedSeconds / step,
);
const sha256 = (filePath) =>
  crypto
    .createHash("sha256")
    .update(fs.readFileSync(filePath))
    .digest("hex");
const result = {
  schemaVersion: 1,
  analysisKind: `exploratory_${evidenceKind}_reassignment_diagnostic`,
  baselineScorePath,
  baselineScoreSHA256: sha256(baselineScorePath),
  inferenceRawPath: rawPath,
  inferenceRawSHA256: sha256(rawPath),
  scorePath,
  scoreSHA256: sha256(scorePath),
  referenceRTTMPath: rttmPath,
  referenceRTTMSHA256: sha256(rttmPath),
  frameStepSeconds: step,
  collarSeconds: 0.25,
  reassignmentCount: occurrenceDiagnostics.length,
  beneficialReassignments,
  harmfulReassignments,
  neutralReassignments,
  beneficialSeconds: beneficialFrames * step,
  harmfulSeconds: harmfulFrames * step,
  neutralScoredSeconds: neutralFrames * step,
  netDeltaSeconds: (beneficialFrames - harmfulFrames) * step,
  baselineAccuracy: baselineScore.evaluation.attributionAccuracy,
  resolvedAccuracy: score.evaluation.attributionAccuracy,
  choiceOracleAccuracy:
    (baselineCorrectFrames + beneficialFrames) / scoredFrames,
  transitions: [...transitionGroups.values()]
    .map((group) => ({
      ...group,
      scoredSeconds: group.scoredFrames * step,
      netDeltaSeconds: group.netDeltaFrames * step,
    }))
    .sort((left, right) => left.transition.localeCompare(right.transition)),
  occurrences: occurrenceDiagnostics.sort(
    (left, right) =>
      left.start - right.start ||
      left.end - right.end ||
      left.occurrenceId.localeCompare(right.occurrenceId),
  ),
};

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, `${JSON.stringify(result, null, 2)}\n`, {
  flag: "wx",
});
console.log(JSON.stringify(result, null, 2));
