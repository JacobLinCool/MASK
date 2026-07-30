---
name: milk-transcribe-api
description: Use MILK Transcribe's local HTTP API to read recordings, transcripts and speakers as context, and to curate scene hotword vocabularies. Use when an agent needs meeting/interview transcripts, speaker attribution, or maintains MILK Transcribe's recognition hints.
triggers:
  - milk transcribe api
  - milk transcribe transcript
  - meeting transcript
  - speaker diarization
  - hotword
  - 場景詞彙表
---

# MILK Transcribe API

MILK Transcribe transcribes and diarizes recordings locally. Its HTTP API exposes recordings,
transcripts, speakers, and per-scene **hotword vocabularies** (recognition hints fed to the
transcription model).

## Connecting

The server runs on `127.0.0.1`. Start it with `milk-transcribe serve` (default port **27121**), or the
MILK Transcribe.app starts one using the port in its settings.

```sh
BASE=http://127.0.0.1:27121
curl -s $BASE/v1/health          # no auth required; use to discover the port is right
```

If a token is configured (`milk-transcribe serve --token T`), send `Authorization: Bearer T` on every
request except `/v1/health` and `/v1/openapi.json`.

Full machine-readable spec: `GET /v1/openapi.json` (browsable at `/docs`).

## Core concept: scenes

A **scene** (`collection` in the API) is a recurring context — a weekly meeting, a course, a
podcast. Scenes own recordings; members are derived from who was confirmed in them. Every
recording belongs to a scene: recordings with no explicit scene belong to the **default
scene**, addressable at the stable id `default`.

Each scene has a **vocabulary**: terms fed to the model as hotwords so it spells names and
jargon correctly. A scene may hold unlimited terms, but only a bounded active subset (100)
is sent — all `pinned` terms plus the newest others. Terms past the cap have
`active: false` and are not sent until pinned.

## Reading a scene as context

One request returns everything about a scene. There is intentionally **no server-side search
or filtering** — fetch the whole thing and slice it locally with `jq`.

```sh
curl -s $BASE/v1/collections/default/context            # the whole scene
curl -s $BASE/v1/collections/$ID/context?transcripts=none   # metadata only (no transcript text)
```

Response shape:

```jsonc
{
  "scene":   { "id", "name", "isDefault", "recordingCount", "totalDurationSeconds" },
  "members": [ { "id", "name", "aliases": [], "isSelf", "appearsInRecordings", "preAddedOnly" } ],
  "vocabulary": [ { "id", "term", "pinned", "active", "addedAt" } ],
  "effectiveHotwordPrompt": "…the exact prompt currently sent to the model, or null…",
  "recordings": [ {
    "id", "title", "durationSeconds", "sourceType", "createdAt", "hasTranscript",
    "transcript": [ { "start", "end", "speaker", "text" } ],   // null when transcripts=none
    "summaries":  [ { "template", "content", "stale", "createdAt" } ]
  } ]
}
```

`speaker` is the person's name once a speaker is confirmed, otherwise a raw cluster label
(`S01`, `S01·2`). `stale: true` means the transcript changed after the summary was written.

Useful slices:

```sh
# all text from one scene
curl -s $BASE/v1/collections/$ID/context | jq -r '.recordings[].transcript[]?.text'

# what one person said
curl -s $BASE/v1/collections/$ID/context \
  | jq -r '.recordings[].transcript[]? | select(.speaker=="王小明") | .text'

# terms currently NOT being sent to the model
curl -s $BASE/v1/collections/$ID/context | jq '.vocabulary[] | select(.active|not) | .term'
```

## Curating hotwords

The curation loop is: **read context → decide → write back**.

Replace a scene's whole vocabulary (idempotent; terms that already exist keep their
`addedAt`, so recency ordering is not reset):

```sh
curl -s -X PUT $BASE/v1/collections/$ID/vocabulary \
  -H 'Content-Type: application/json' \
  -d '{"terms":[{"term":"易用性評估","pinned":true},{"term":"陽明交大"}]}'
```

Terms omitted from the list are removed. Blank terms are ignored. Single-term operations:

```sh
curl -s -X POST   $BASE/v1/collections/$ID/vocabulary -d '{"term":"京都","pinned":true}'
curl -s -X PATCH  $BASE/v1/vocabulary/$TERM_ID        -d '{"pinned":true}'
curl -s -X DELETE $BASE/v1/vocabulary/$TERM_ID
```

People's names **and aliases** are also fed as hotwords for scenes they belong to, so keeping
aliases accurate matters as much as the vocabulary:

```sh
curl -s -X PATCH $BASE/v1/persons/$PERSON_ID -d '{"aliases":["小明","明哥"]}'
curl -s -X PUT   $BASE/v1/self -d '{"name":"林振可","aliases":["振可"]}'   # the app user
```

Guidance when curating:

- Add **verbatim** terms — proper nouns, jargon, product names. A prose description of the
  topic does **not** work; only literal terms bias the model.
- Terms absent from the audio are harmless (they do not get injected into transcripts), so a
  generous list is safe. The 100-term active cap is the real constraint — `pin` what must
  always apply.
- Changes take effect on the **next** transcription. Existing transcripts are unaffected
  unless re-transcribed.

## Other endpoints worth knowing

```sh
GET  /v1/recordings                      # all recordings
GET  /v1/recordings/{id}/segments        # segments of one recording
GET  /v1/recordings/{id}/export?format=  # txt|md|srt|vtt|json|csv
GET  /v1/recordings/{id}/speakers        # clusters + person assignment
POST /v1/transcriptions                  # {"path": "/abs/file.wav"} → job
POST /v1/recordings/{id}/retranscribe    # re-run with the current vocabulary
GET  /v1/jobs/{id}                       # poll a job; /events streams SSE
GET  /v1/persons, /v1/collections        # people, scenes
GET  /v1/stats/overview                  # library stats
```

Transcription is asynchronous: `POST /v1/transcriptions` returns `jobId` and `recordingId`;
poll `GET /v1/jobs/{jobId}` until `state` is `done` or `failed`.

## Cautions

- Everything is local and unencrypted; the API exposes full transcripts of private
  conversations. Treat responses as sensitive.
- `POST /v1/recordings/{id}/retranscribe` discards the existing transcript, including manual
  edits (people and voiceprints survive). Do not call it to "refresh" casually.
- `DELETE` endpoints are immediate and permanent.
