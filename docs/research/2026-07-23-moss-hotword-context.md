# MOSS-Transcribe-Diarize 的 hot word 與 context 支援研究

日期：2026-07-23。實驗環境：`~/experiments/`（M5 Pro、mlx-audio-swift `542fffa`，與 MILK Transcribe `Package.resolved` pin 的 revision 相同）。

## TL;DR

**模型原生支援，且實測有效。** MOSS-Transcribe-Diarize 是 audio-LLM，指令是 prompt 的一部分；官方文件提供 hotword recipe（在預設 prompt 後接「热词提示：…」／`Hotwords: …`）。實測：hotword 能修正專有名詞（「珍珠汉神户」→「京都和神户」）與人名（「吕浩乾」→「吕振可」），不在音檔中的 hotword **零幻覺注入**，時間戳與語者標籤格式不受影響。唯一的整合障礙在 mlx-audio-swift：MILK Transcribe 使用的串流 API `generateStream` 把 `prompt: nil` 寫死，需要一個約 5 行的上游 PR（或暫時 fork）把 prompt 傳下去。

## 模型層事實（上游文件）

- 預設 prompt（中文）：「请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。」
- 官方 `examples/prompts.md` 有三種 recipe：帶時間戳的 diarization（預設）、僅語者標籤、**hotword hints**（在預設 prompt 後接 `热词提示：热词1, 热词2, 热词3` 或英文 `Hotwords: ...`）。
- 128k context window——prompt 空間非常充裕；官方未記載 hotword 數量上限。
- Python 端以 `build_transcription_messages()` 組 prompt，CLI 有 `--prompt` 參數。

## mlx-audio-swift 現況（pin `542fffa`）

`Sources/MLXAudioSTT/Models/MossTranscribeDiarize/MossTranscribeDiarize.swift`：

- `buildPrompt(audioTokenCount:prompt:)`：自訂 prompt 非空就取代預設；若 prompt 內含 `<|audio_pad|>` 則整段直接當完整 chat template（可完全客製，包括 system prompt 與音訊前後的文字位置），否則包進標準模板：`system(You are a helpful assistant) → user(<audio>…</audio>\n{prompt}) → assistant`。
- 非串流的 `generate(audio:maxTokens:…:prompt:)` **已公開支援 prompt**。
- **MILK Transcribe 用的 `generateStream(audio:generationParameters:)` 在內部呼叫 `generateSingleChunk` 時寫死 `prompt: nil`**（line 357）；`generateSingleChunk` 本身有 prompt 參數但在 `private extension` 內，外部不可及。
- 截至 2026-07-23 上游 main 仍未把 prompt 接進 `generateStream`（該檔最新 commit 是 #225 quantized KV cache）。
- Swift 版預設 prompt 是官方中文 prompt 的英譯版；實測英文 prompt + `Hotwords:` 同樣有效。

## 實測結果（六組 A/B）

測試音訊：44.6 分鐘台灣華語 UX 訪談的切片（前次評估中 MOSS 的已知錯誤處）。

| # | 實驗 | 結果 |
|---|------|------|
| 1 | `G_204_kobe.wav` baseline | 重現錯誤：「去了日本的**珍珠汉神户**」 |
| 2 | 同片 + 中文 prompt「热词提示：京都, 神户」 | **修正**：「去了日本的**京都和神户**」；時間戳／語者不變，且把原本黏在一起的兩句正確斷開 |
| 3 | 同片 + **無關** hotword（量子力学、台积电、呂振可） | 輸出與 baseline 逐字相同——**不會幻覺注入**，也不會亂改別的字 |
| 4 | 同片 + 英文 prompt `Hotwords: 京都, 神户` | 同樣修正成功——**不必遷就中文 prompt** |
| 5 | 自介段（full 100–120s）+ `Hotwords: 呂振可` | 「我是**吕浩乾**」→「我是**吕振可**」；模型把正體 hotword 正規化成上下文的簡體字形，只修正錯字 |
| 6 | `G_204` + 純語意 context（「受訪者上週去日本關西（京阪神）自由行」，無逐字 hotword） | **幾乎無效**：「珍珠汉神户」→「珍珠和神户」仍錯——**逐字 hotword 才是有效機制**，背景描述不可靠 |

另外對 3 分鐘中段片段餵 10 個 hotword（混合在場與不在場詞彙）：全程零注入；在場的「国泰」不會被過度展開成 hotword 給的「國泰航空」。

### 已觀察的副作用（皆無害但需知道）

- **字形跟隨**：正體 hotword 偶爾讓鄰近輸出整段切成正體（3 分鐘測試中 131–155s 一整塊變正體）。MILK Transcribe 既有 opencc `s2twp` 後處理會統一，無實害。
- **輕微 segmentation 變動**：prompt 改變會讓貪婪解碼路徑略變（一個 0.6s 的「国泰」backchannel 疊話段在 hotword 版被併掉；「阿勾达／阿高达」拼法漂移）。內容完整性不受影響。
- 語意 context 描述（實驗 6）雖無修正力，但也沒破壞格式——prompt 前綴自由文字是安全的。

## MILK Transcribe 整合建議

1. **上游 PR（首選）**：給 `generateStream` 加 `prompt: String? = nil`（或加進 `STTGenerateParameters`），內部傳給 `generateSingleChunk` 即可，~5 行。被接受前可短暫 fork 或用 `Package.swift` 指 local path。
2. **MILK Transcribe 端管線**：
   - `TranscriptionOptions` 加 `hotwords: [String]`（也可留 `customPrompt: String?` 作進階逃生口）。
   - `MossTranscriber` 組 prompt：預設英文指令 + `Hotwords: ` + `joined(separator: ", ")`；空清單就不加後綴（維持現行為）。
   - 檔案模式逐塊與 live 模式逐 turn 都帶同一份 prompt（prefill 成本可忽略：10 個 hotword ≈ 數十 token）。
3. **hotword 來源（MILK Transcribe 的獨特優勢）**：場景（collection）成員的人名（衍生∪預加成員，辨識候選機制已有這份名單）＋場景層級自訂詞彙表（新 UI／API）。實驗 3、5 證明整份餵下去是安全的：在場的被修正、不在場的零污染。
4. **保守上限**：官方未給上限；建議先 cap ~50 詞（128k context 技術上遠不止，但未驗證大清單的偏置品質）。
5. **不要做的**：用背景描述取代逐字 hotword（實驗 6 無效）；用 prompt 要求繁體輸出（部分生效、不可靠，opencc 照留）。

## 重現方式

`~/experiments/mlx-audio-swift` 的 STT CLI 已加 `--prompt` 旗標（patch 見 `stt-cli-prompt.patch`，非串流路徑直接呼叫公開的 `generate(…, prompt:)`）：

```sh
cd ~/experiments/mlx-audio-swift
swift build -c release --product mlx-audio-swift-stt   # metallib 已 colocated 於 .build/release/
./.build/release/mlx-audio-swift-stt \
  --model OpenMOSS-Team/MOSS-Transcribe-Diarize \
  --audio ~/experiments/clips/G_204_kobe.wav \
  --output-path /tmp/out --format txt --max-tokens 1024 \
  --prompt "Transcribe the audio into text. Start each segment with the start timestamp and speaker label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each segment with the ending timestamp to clearly mark the segment range. Hotwords: 京都, 神户"
```

## 進度更新（2026-07-24）：fork 已實作兩個上游功能

在本地 fork `JacobLinCool/mlx-audio-swift` 開了 branch **`feat/moss-prompt-and-logprobs`**（已 push），MILK Transcribe 的 `Package.swift` 已改指這個 branch（`MilkTranscribeEngine` 建置通過）。兩個功能都是**加法式、opt-in**，透過 `STTGenerateParameters` 走既有的 `generateStream(audio:generationParameters:)` 協定，不動簽名：

1. **prompt 接進 `generateStream`**：先前 `generateStream` 內部寫死 `prompt: nil`，客製 prompt（hotword）只有非串流 `generate()` 能用。現在 `STTGenerateParameters.prompt` 會一路傳到 `generateSingleChunk`。實測 `--stream --prompt "…Hotwords: 京都, 神户"` 成功修正「珍珠汉神户→京都和神户」。
2. **top-K token logprobs**：`STTGenerateParameters.logprobsTopK > 0` 時，逐生成 token 擷取 top-K log-softmax（全 vocab），放進 `STTOutput.tokenLogprobs`（與 generated tokens 1:1 對齊）。因為 `[S01]` 解碼為 `[S`,`0`,`1`,`]`，speaker 選擇就是「`[S0` 後那個數字位」對數字 token 的分布——near-tie（如 `1`=S01 vs `2`=S02）即代表兩位聲學相近的 speaker。關閉時零成本。

**驗證所見**：kobe 片與 3 分鐘片的所有 speaker 決策 digit 機率都 ≥0.97（p≈1.0），MOSS 對 digit token 極度自信，乾淨音訊上看不到 near-tie。→ 下游用 digit logits 修相近 speaker 的訊號，只有在真正模糊的音訊（重疊語音、相似嗓音）才會出現；這個功能提供了觀察的原料。

CLI：fork 的 `mlx-audio-swift-stt` 也加了 `--prompt` 與 `--logprobs-top-k`（JSON 輸出 `token_logprobs`）。

**尚未做（follow-on，需產品決策）**：MILK Transcribe 端消費——`TranscriptionOptions.hotwords`／`MossTranscriber` 組 prompt（場景成員人名＋詞彙表當來源）、以及讀 `tokenLogprobs` 做 speaker 分布調校。目前 fork 功能就緒、MILK Transcribe 已可存取，但 MILK Transcribe 尚未實際傳 hotword 或讀 logprobs。
