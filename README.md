# MASK

完全原生的 macOS 轉錄與語者分割 app——Swift + MLX，無 Python。

- **轉錄＋語者分割**：[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（經 [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift)），單一模型同時輸出文字、時間戳與語者標籤
- **即時模式**：SileroVAD ＋ Smart Turn v3 語意斷句 ＋ MOSS 逐 turn 轉錄，存檔後自動跑正式辨識
- **長期人物識別**：FluidAudio（WeSpeaker CoreML）聲紋，跨錄音自動認出「這個 speaker 是誰」；Collection 群組限縮候選
- **前後分離**：內嵌 localhost HTTP API（REST＋SSE＋WebSocket），UI 與外部 agent 共用同一套服務，`/docs` 有 API 文件
- **時間軸 UI**：波形＋語者泳道＋播放同步＋segment 編輯
- **後處理 chain**：OpenCC 簡轉繁（台灣用語）、盤古之白、本地 LLM 智慧格式化（Ternary-Bonsai-27B）
- **多格式匯出**：TXT／Markdown／SRT／VTT／JSON／CSV × 三種文字層（原文／後處理／人工編修）
- **統計面板**：總時長字數、每人發言量（Swift Charts）、per-collection
- **摘要抽屜**：按需生成會議紀錄／重點摘要／每人觀點（本地 [Ternary-Bonsai-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit) 2-bit thinking LLM、map-reduce 處理長逐字稿、逐字稿改動自動標過期；未註冊本地引擎時退回 Apple Foundation Models）

## 需求

- macOS 26+（Apple Silicon）
- Xcode 26+（含 Metal toolchain）

## 建置

```sh
# CLI 與核心套件
swift build -c release

# 測試（不需 GPU 的部分）
swift test

# App（先產生 Xcode 專案；CLI 建置需跳過 plugin 信任提示，Xcode GUI 開啟則點一次「信任」即可）
cd Apps/Mask && xcodegen && \
  xcodebuild -project Mask.xcodeproj -scheme Mask -configuration Release \
    -skipPackagePluginValidation -skipMacroValidation build
```

## CLI

```sh
# 轉錄音訊檔（首次會下載模型 ~1.8GB）
mask transcribe 錄音.mp3 --verbose

# JSON 輸出
mask transcribe 錄音.mp3 --json > result.json

# 統計總覽
mask stats
```

## 架構

```
Sources/
├─ MaskData    # GRDB(SQLite)：schema、records、repositories
├─ MaskCore    # domain 邏輯：pipeline、engine protocols、辨識演算法、後處理、匯出（無 MLX，CI 可測）
├─ MaskEngine  # MLX／CoreML 引擎：MOSS、SileroVAD、SmartTurn、FluidAudio 聲紋、即時 session
├─ MaskServer  # FlyingFox HTTP API：REST＋SSE＋WebSocket、OpenAPI
└─ MaskCLI     # headless CLI（transcribe / serve / stats）
Apps/Mask/     # SwiftUI app（xcodegen 生成專案；Cmd+, 設定含模型管理與致謝）
```

`swift test` 跑 59 個單元／整合測試，全部不需 GPU（mock 引擎＋合成聲紋向量），CI 可跑。
GPU 實測用 CLI 對真實音檔驗收。

語者資料模型分三層：模型輸出的 local 標籤（S01，僅塊內一致）→ 錄音內 cluster → 跨錄音 person。人工修正永遠優先於自動指派。

## 里程碑

- [x] M1 檔案轉錄 end-to-end（CLI＋極簡 UI）
- [x] M2 HTTP API（jobs、SSE 進度、六種格式匯出、bearer auth、`mask serve`）
- [x] M3 時間軸 UI（波形＋語者泳道＋縮放）＋播放同步＋segment 編輯＋後處理 chain（OpenCC s2twp／盤古之白／Apple Foundation Models）
- [x] M4 人物識別（FluidAudio 聲紋、KMeans 跨塊修復、跨錄音自動辨識、人物管理 UI＋API）
- [x] M5 麥克風即時轉錄（SileroVAD＋Smart Turn v3 語意斷句＋逐 turn MOSS、live WebSocket API、存檔續跑正式 identify）
- [x] M6 Collections＋統計面板（Swift Charts）＋任務中心＋模型管理＋設定＋致謝頁＋OpenAPI 完備性測試
- [x] M7 摘要抽屜（三種模板、map-reduce、過期偵測、API＋右側 inspector UI）

## 已知問題

**SPM 建置的 CLI 缺 metallib**：SwiftPM 不會編譯 mlx-swift 的 Metal shaders，直接跑 `mask` 會噴
`MLX error: Failed to load the default metallib`。解法：把一份 `mlx.metallib` 放到執行檔旁邊
（`.build/release/mlx.metallib`）。可從 Python 的 `mlx` wheel（`site-packages/mlx/lib/mlx.metallib`）
或任何 Xcode 建置產物複製。Xcode 建置的 app 沒有此問題（會自動打包 `mlx-swift_Cmlx.bundle`）。

**模型輸出為簡體中文**：MOSS 訓練如此。s2twp 簡轉繁後處理將於 M3 加入。

## 致謝與授權

程式碼 MIT。使用的模型與套件：

- [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)（OpenMOSS）
- [mlx-audio-swift](https://github.com/Blaizzy/mlx-audio-swift)（MIT）
- [Smart Turn v3](https://github.com/pipecat-ai/smart-turn)（BSD-2-Clause）
- [Ternary-Bonsai-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-27B-mlx-2bit)（prism-ml，Apache 2.0）— 摘要與智慧格式化
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [GRDB.swift](https://github.com/groue/GRDB.swift)（MIT）
