# MILK Transcribe

**Private meeting memory for macOS — local-first transcription, diarization, persistent speaker identity, and summaries, with optional remote file-transcription compute.**

MILK Transcribe is a native SwiftUI app for people who need searchable meeting memory. By default it runs speech recognition, speaker diarization, voiceprint matching, and optional LLM summaries on Apple Silicon. File transcription can explicitly prefer a configured remote compute endpoint; MILK Transcribe sends independent lossless FLAC chunks and falls back to local before fan-out if remote health or warm-up fails. If remote execution fails after fan-out, MILK Transcribe cancels and drains the remote run, discards all remote partial output, and reruns the complete chunk plan locally. Live capture and identity data remain local.

## Why MILK Transcribe

Most transcription products stop at “speaker 1” and “speaker 2,” and many send the original recording to a cloud service. MILK Transcribe treats a person's identity as durable local knowledge:

- MOSS produces the transcript, timestamps, and context-aware local speaker labels together.
- A second, full-recording FluidAudio pass (pyannote Community-1 segmentation, WeSpeaker embeddings, and PLDA/VBx clustering) determines who spoke when; deterministic timeline fusion aligns those speakers back to MOSS's text and timestamps.
- MOSS's chunk-local labels remain available as an auditable raw layer. Annotated speakers are recording-global, and confirmed voiceprints link the same person across later recordings.
- Manual corrections always win over automatic assignments.
- “Scenes” grow their membership from recordings instead of requiring a roster to be maintained by hand.
- Every recording can produce meeting minutes, a TL;DR, or a per-speaker viewpoint analysis.

## What it does

- **Transcription:** MOSS-Transcribe-Diarize on MLX produces text, timestamps, and a raw speaker-label layer.
- **Optional remote acceleration:** long recordings fan out as independent FLAC chunks to a configured endpoint. Preflight failures select local immediately; runtime failures discard that remote attempt and rerun the whole plan locally.
- **High-accuracy diarization:** FluidAudio's offline Community-1 + WeSpeaker + PLDA/VBx pipeline creates a recording-level speaker timeline, then fuses it with the MOSS timestamps.
- **Persistent people:** WeSpeaker voiceprints identify a confirmed speaker across recordings.
- **Live capture:** microphone, system audio, or a drift-compensated mix of both.
- **Local summaries:** Ternary-Bonsai-27B 2-bit on MLX, including map-reduce for long transcripts.
- **Codex summaries:** an official `codex://threads/new` deep link opens a pre-filled task; short-lived localhost callbacks stream human-readable progress and return the final Markdown to MILK Transcribe.
- **3D voiceprint space:** an interactive PCA projection shows how voice embeddings cluster.
- **Editable timeline:** waveform, speaker lanes, synchronized playback, and segment-level corrections.
- **Bilingual interface:** native English and Traditional Chinese localization, including permission prompts, model states, and live job progress.
- **Local API:** REST, SSE, and WebSocket endpoints share the same `MilkTranscribeServices` facade as the SwiftUI app.
- **Exports:** TXT, Markdown, SRT, VTT, JSON, and CSV across raw, processed, or manually edited text.

## Two summary modes

| Mode | Audio | Transcript | Inference | Extra download |
| --- | --- | --- | --- | --- |
| Built-in MLX | Stays on the Mac | Stays on the Mac | Runs locally | ~8.5 GB summary model |
| Codex | Stays on the Mac | Read by the user's Codex task through localhost, then handled under their OpenAI/Codex plan | Runs in Codex | None |

The setting is explicit because these are different privacy contracts. Selecting Codex never uploads the audio file, but the transcript is intentionally provided to Codex. Selecting the built-in model keeps the entire pipeline offline.

## Codex callback design

```text
MILK Transcribe UI
  │ creates immutable transcript snapshot + one-time capability
  ▼
codex://threads/new?prompt=…
  │ user reviews and sends the pre-filled task
  ▼
Codex ── GET /context ───────────────► MILK Transcribe localhost server
  │     POST /progress (0.15…0.90) ─► UI progress meter
  └──── POST /complete (Markdown) ──► GRDB summary record
                                      capability expires immediately
```

The job freezes the transcript and its fingerprint when it starts. If somebody edits the transcript while Codex is working, the returned summary is correctly marked stale. The capability token exists only in memory, authorizes exactly one job, cannot replace the app's long-lived API token, and is invalidated on completion or failure. Progress updates are restricted to concise user-visible status; the prompt explicitly forbids returning hidden reasoning or chain-of-thought.

## Architecture

```text
Sources/
├─ MilkTranscribeData    GRDB schema, records, repositories
├─ MilkTranscribeCore    Domain logic, pipelines, identity, summaries, Codex bridge
├─ MilkTranscribeEngine  MLX/CoreML engines, MOSS, VAD, Smart Turn, live capture
├─ MilkTranscribeRemote  Remote health check, FLAC upload, and streamed engine events
├─ MilkTranscribeServer  FlyingFox HTTP API, SSE, WebSocket, Codex callbacks
└─ MilkTranscribeCLI     Headless transcribe / serve / stats commands

Apps/MilkTranscribe/     Thin SwiftUI shell; UI and HTTP handlers call MilkTranscribeServices
```

Speaker data has three layers: auditable MOSS local labels (for example `S01`, scoped to a chunk), high-accuracy recording-level clusters, and cross-recording people. Strong FluidAudio timeline evidence may correct a MOSS label in the annotated layer; label consensus fills small diarizer boundary gaps. Manual corrections always override both automatic systems.

## Requirements

- macOS 26+
- Apple Silicon
- Xcode 26+ with the Metal toolchain
- [XcodeGen](https://github.com/yonaskolb/XcodeGen)
- Codex/ChatGPT desktop app only if using the optional Codex summary mode

## Build and run

```sh
git clone <repository-url>
cd MILK Transcribe

# Build the release app. This generates the Xcode project first.
make app

# Launch the built app.
open Apps/MilkTranscribe/DerivedData/Build/Products/Release/MILK Transcribe.app

# Or install it into /Applications (replaces an existing MILK Transcribe install).
make install
```

The first transcription downloads MOSS (~1.8 GB). The first high-accuracy speaker analysis downloads FluidAudio's offline diarization and voiceprint models. The built-in summary mode downloads Ternary-Bonsai-27B (~8.5 GB); choosing Codex avoids that download.

### CLI

```sh
make cli

.build/release/milk-transcribe transcribe meeting.mp3 --verbose
.build/release/milk-transcribe transcribe meeting.mp3 --json
.build/release/milk-transcribe transcribe meeting.mp3 \
  --remote-url https://compute.example.com/ \
  --remote-token "$MILK_TRANSCRIBE_REMOTE_TOKEN" \
  --remote-model OpenMOSS-Team/MOSS-Transcribe-Diarize@<immutable-revision>
.build/release/milk-transcribe stats
```

The app exposes the same choice in **Settings → General → File transcription compute**.
Remote mode is opt-in and applies to file transcription only.

## Test

```sh
swift test
```

The suite covers data migrations, transcript export, MOSS/timeline fusion (including wrong labels and boundary gaps), recording-level diarization, persistent identity, summary map-reduce, API/OpenAPI completeness, and the Codex capability/progress/completion lifecycle. Tests use in-memory GRDB databases, synthetic audio, and mock inference engines, so no GPU model download is required.

For a quick manual demo:

1. Import any meeting audio, or open **Live Recording** and select microphone, system audio, or both.
2. Confirm or correct the people MILK Transcribe recognized.
3. Open the summary drawer and choose meeting minutes, TL;DR, or per-speaker viewpoints.
4. In **Settings → General → Summary generation**, choose **Built-in MLX model** or **Codex**.
5. With Codex selected, click **Generate with Codex**, review the pre-filled task, and press Send. MILK Transcribe shows each callback stage and then renders the returned Markdown.

## How Codex and GPT-5.6 were used

Codex was a development collaborator throughout Build Week, not a one-shot code generator. GPT-5.6 sessions were used to:

- trace the multi-module Swift architecture and preserve the `MilkTranscribeServices` boundary;
- diagnose a silent Core Audio process tap from the API's allow-list/exclusion semantics;
- design the one-time-capability bridge from first principles, including transcript snapshotting, callback authorization, lifecycle cleanup, and privacy copy;
- implement Swift domain, server, and SwiftUI changes together with focused unit and HTTP integration tests;
- review the final diff against the product's no-fallback, no-legacy, local-first constraints.

The runtime Codex integration is also part of the product: users can delegate structured meeting analysis to a Codex task and watch that agent report progress back into a native macOS UI.

## Models and libraries

- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
- [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift) (MIT)
- [MLX / mlx-swift](https://github.com/ml-explore/mlx-swift) (MIT)
- [FluidAudio](https://github.com/FluidInference/FluidAudio) / pyannote Community-1, WeSpeaker, and PLDA/VBx
- [Smart Turn v3](https://github.com/pipecat-ai/smart-turn) (BSD-2-Clause)
- [Ternary-Bonsai-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit) (Apache-2.0)
- [GRDB.swift](https://github.com/groue/GRDB.swift) (MIT)
- [FlyingFox](https://github.com/swhitty/FlyingFox) (MIT)
- [SwiftyOpenCC](https://github.com/ddddxxx/SwiftyOpenCC) / OpenCC

## License

MIT — see [LICENSE](LICENSE).
