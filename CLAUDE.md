# MILK Transcribe

本機端的錄音轉錄與語者辨識 app（macOS）。SPM package ＋ `Apps/MilkTranscribe`（xcodegen 生成的薄殼 SwiftUI）。

## 建置

```sh
make generate # 用 xcodegen 產生 Apps/MilkTranscribe/MilkTranscribe.xcodeproj
make app      # 建 macOS app（generate + xcodebuild，Release）
make run      # 建置並開啟 app
make install  # 建置並安裝到 /Applications
make cli      # 建 .build/release/milk-transcribe（會自動補 mlx.metallib）
make test     # swift test --force-resolved-versions --jobs 2（無 GPU、用 mock 引擎）
make scripts  # 靜態驗證 scripts/、Info.plist、entitlements、workflows
make check    # scripts + test + app，本機版的完整 CI gate
make package  # Developer ID 簽章／公證的發布產物
```

`--jobs 2` 是本機同時開著 Xcode 時的記憶體讓步，**CI 上刻意不帶**（見
`.github/workflows/ci.yml`）。

`xcodebuild` 的輸出用管線接時退出碼會被吃掉——判斷成功要看 `** BUILD SUCCEEDED **`。

在 MilkTranscribeData／MilkTranscribeCore 的 struct 加欄位後若 `swift test` 出現 SIGBUS/SIGSEGV 亂炸，
那是 incremental build 的 layout 偏移，`rm -rf .build/arm64-apple-macosx/debug` 即解，
不要去追程式碼。

## 架構

```
MilkTranscribeData    GRDB／schema／migrations／repositories（不依賴上層）
MilkTranscribeCore    domain 邏輯、pipeline、engine protocols、服務 facade（無 MLX）
MilkTranscribeEngine  唯一接觸 MLX / mlx-audio-swift / FluidAudio 的層
MilkTranscribeRemote  遠端轉錄 backend 的 client（FLAC 分塊上傳、SSE 解碼），無 MLX
MilkTranscribeServer  FlyingFox HTTP API
MilkTranscribeCLI     headless 驗證用
Apps/MilkTranscribe   SwiftUI 薄殼——UI 與 HTTP handler 都打 MilkTranscribeServices facade

MilkTranscribeDiarizationBenchmarkKit  可重現的 diarization 評估（DER／最佳配對），依賴 MilkTranscribeEngine
MilkTranscribeDiarizationBenchmark     上面那顆的 CLI 進入點
```

前後分離的原則：**UI 不直接碰 repository**，一律走 `MilkTranscribeServices`，這樣 API 與 app 行為必然一致。

`MilkTranscribeEngineTests` 與 `MilkTranscribeDiarizationBenchmarkTests` 都經由 `MilkTranscribeEngine` 吃到 MLX，
所以 `swift test` 一定會編整包 MLX（Cmlx 的 C++ TU ＋ metal shader）。CI 靠快取而不是
靠拆 target 來吸收這個成本；本機第一次跑要有心理準備。

## 語者資料模型（三層）

```
segment ──clusterId──▶ speaker_cluster ──personId──▶ person
   │  clusterAssignedBy              │  assignmentMethod        │  centroid ← voiceprints
   │  ∈ {auto, manual}               │  ∈ {auto,suggested,manual}
   │  suggestedClusterId             │  displayLabelOverride
   └─ textRaw                        └─ displayLabel（S01…）
      textCurrent / textCurrentIsEdited  ← text_artifacts 的投影
```

- **segment→cluster**：這句話是誰說的（錄音內身分）
- **cluster→person**：這個錄音內語者是哪個真人（跨錄音身分）
- **person**：跨錄音 identity，centroid 由 voiceprints 累積

## 文字模型：text_artifacts lineage（v9 之後）

`segments.textEdited` 與 `segments.textProcessed` **已經被 `v9-text-artifact-lineage`
`DROP COLUMN` 掉了**，不要再去找它們（`ManualOverridePolicy` 的欄位由
`v10-manual-override-policy` 加入）。現在的形狀是：

```
transcripts ──▶ text_artifacts（樹狀，parentArtifactId）
                  kind ∈ {transcript, processed, human_edit, translation, summary, external}
                  ├─ segment_texts（每個 artifact 的完整逐字內容）
                  └─ processing_runs（哪個 processor／model 從哪個 artifact 產出哪個 artifact）

segments.textCurrent / textCurrentIsEdited
    ＝ 目前 active artifact 的**讀取用物化投影**（連同 charCount 一起維護）
```

- `SegmentRecord.displayText` 現在就是 `textCurrent`，**沒有 coalesce**。
  優先序在寫入 artifact 時就已經決定，讀取端不再做選擇。
- 寫 `textCurrent` 的 UPDATE 刻意**無條件**（不帶 `WHERE textCurrentIsEdited = 0`）：
  它只是投影，決定「要不要覆寫人工」的是上游選了哪個 artifact，不是這句 SQL。
- 切換 active artifact＝`PUT /v1/recordings/:id/text-artifacts/active`，
  這是文字層唯一的還原路徑。

## 核心原則：隱含流程 preserve，明示動作才可 overwrite

「敢積極自動化」的前提不是「自動永遠不能蓋人工」，而是**誰授權的**：

| 觸發來源 | 政策 | 說明 |
|---|---|---|
| 隱含的自動流程（pipeline 續跑、背景重試、匯入後自動辨識……） | `.preserve` | 人工結果原封不動，自動結果只填補非人工的部分 |
| 使用者明示按下重跑，且 UI 已取得破壞性確認 | `.overwrite` | 人工結果會被取代 |

這條規則對**文字**與**語者**兩層都成立，型別是 `MilkTranscribeData/ManualOverridePolicy.swift`
（`preserve` / `overwrite`），rawValue 同時是 SQLite 欄位值、HTTP body 與 job payload
的字面值。

四條不可退讓的細則：

1. **預設值一律 `.preserve`**，而且缺欄位／解不出來也退回 `.preserve`
   （`ManualOverridePolicy.lenient`）。新增任何呼叫端時不要另外挑預設值。
2. **HTTP 層是唯一例外**：未知字串要回 400，**不可**呼叫 `lenient`。
   否則打錯字的 `"overwirte"` 會變成無聲的 no-op，使用者以為重跑了其實沒有。
3. **`.overwrite` 必須有 UI 的明確確認**才送出。API 層不強制，但 app 端沒有確認流程
   就等於把破壞性動作藏在按鈕後面。
4. **可還原性不對稱**：文字層 overwrite 之後舊版本仍在 `text_artifacts` 裡，切回 active
   artifact 就完全復原；**語者層沒有 lineage，overwrite 不可逆**。文案與確認對話框
   要照這個差別分別寫。

### 實作只有一個地方：`MilkTranscribeData/SpeakerClusterCleanup.swift`

語者層的兩句關鍵 SQL 集中在這裡，`SpeakerRepository` 上的同名方法只是薄包裝
（舊文件提到的 `deleteNonManualClusters` / `assignSegmentsAuto` 已經單一化到這裡）：

- `SpeakerClusterCleanup.deleteClusters(_:recordingId:policy:)`
  - `.preserve`：保留任一種人工痕跡的 cluster——`assignmentMethod = 'manual'`、
    **被 `clusterAssignedBy = 'manual'` 的 segment 引用的**、`displayLabelOverride` 非 null。
  - `.overwrite`：**先**把 segment 的 `clusterAssignedBy` 解回 `'auto'`，**再**刪 cluster。
    順序不可調換——反過來的話 FK 只把 `clusterId` 設 NULL，`clusterAssignedBy` 留在
    `'manual'`，之後的自動指派會被下面那條 guard 擋掉，那些 segment 會永遠沒有語者。
- `SpeakerClusterCleanup.assignSegmentAuto(...)` 的 UPDATE 帶
  `AND clusterAssignedBy = 'auto'`。這是「隱含流程不得覆寫人工」在 SQL 層的最後防線，
  **永遠不移除**；要覆寫人工的唯一合法途徑是先跑 `deleteClusters(policy: .overwrite)`。

顯示優先序（語者名稱）仍是人工優先：
`displayLabelOverride ?? displayLabel`（`SpeakerClusterRecord.effectiveLabel`）。

**新增任何自動化流程時，先確認它走的是這兩個入口。** 加了新的人工可編修欄位時，
也要同步加進 `deleteClusters` 的 `.preserve` 保留條件，否則重跑辨識會靜默清掉使用者的編修。

> 給未來的 agent：這一節常被誤讀成兩種錯的實作。
> **錯法一**：「自動永遠不能蓋人工」——那會讓使用者按了「重跑並覆寫」卻什麼都沒發生。
> **錯法二**：「誰後寫誰贏」——那會讓背景重試靜默吃掉一小時的人工校對。
> 正確的判準只有一個：**這次寫入的授權來自使用者的明示動作，還是來自流程自己？**

### 提案（suggestion）不是指派

`segments.suggestedClusterId` 是「系統懷疑這句其實是別人說的」，刻意與 `clusterId` 分開存：
提案**不動現行指派**。接受提案才寫入 `clusterId` 並轉為 `manual`；駁回則保留原指派但同樣
轉為 `manual`（避免下次又被提案打擾）。

## 人工可編修的項目

| 項目 | 入口 |
|---|---|
| 片段文字 | `PATCH /v1/segments/:id`（欄位名是 **`text`**；顯式 `null` 還原成最近的自動版本） |
| 片段語者 | `PUT /v1/segments/:id/speaker`（clusterId；null 解除） |
| 語者提案 | `POST /v1/segments/:id/speaker/suggestion`（accept: bool） |
| 片段時間 | `PUT /v1/segments/:id/timing` |
| 語者改名 | `PATCH /v1/speakers/:clusterId`（label；null 還原） |
| 新增語者 | `POST /v1/recordings/:id/speakers` |
| cluster→人物 | `POST/DELETE /v1/speakers/:clusterId/assign` |
| 人物名字/別稱/配色 | `PATCH /v1/persons/:id` |
| 逐字稿版本歷程 | `GET /v1/recordings/:id/text-artifacts` |
| 切換顯示的版本（還原） | `PUT /v1/recordings/:id/text-artifacts/active` |

`PATCH /v1/segments/:id` 的三態語義是這張表裡最容易寫錯的一條：
**省略 `text` ＝ 什麼都不做**，顯式 `null` 才是還原。把「缺欄位」也當成 null 的話，
一個 `PATCH {}` 就會靜默毀掉使用者的人工編修（`Patchable<String>` 就是為了這件事存在）。

### 帶 `manualOverride` 的重跑端點

| 端點 | 可選政策 | 可還原性 |
|---|---|---|
| `POST /v1/recordings/:id/postprocess` | `preserve`（預設）／`overwrite` | 文字層可從 `text_artifacts` 還原 |
| `POST /v1/recordings/:id/identify` | `preserve`（預設）／`overwrite` | **不可還原** |
| `POST /v1/recordings/:id/retranscribe` | **刻意沒有這個參數** | 不可還原 |

`retranscribe` 沒有 `manualOverride` 是設計決定，不是漏做：它會刪掉整棵
`text_artifacts` 並重建 segments（全新 id），兩層同時覆寫且文字 lineage 一併銷毀，
`preserve` 在語義上無法定義。加一個永遠無效的參數只會做出假承諾。

## Hotword（場景詞彙表）

每段錄音都屬於某個場景；`collectionId` 為 null 一律解讀為**預設場景**
（`CollectionRecord.defaultId = "default"`，開機 `ensureDefaultScene()` 冪等 seed）。

`HotwordPromptBuilder` 把「場景人物的名字＋別稱」∪「詞彙表啟用集」組成 MOSS 的
`Hotwords:` prompt，由 `JobOrchestrator` 注入 `options.prompt`。詞彙表可存無限筆，
但只有啟用集（pinned 全上＋非 pinned 依新到舊補到 100）會送進模型。

**逐字 hotword 才有效**；純語意的背景描述無效（已實測）。

## Agent 介面

`.agents/skills/milk-transcribe-api/SKILL.md` 是給外部 agent 的使用說明。
`GET /v1/collections/:id/context` 一次交出整個場景（成員、詞彙表、實際送出的 prompt、
所有錄音與逐字稿）——**刻意不做 server 端搜尋/過濾**，呼叫端自己用 jq 切。

改動 API 時記得同步 `Sources/MilkTranscribeServer/Resources/openapi.json`，
完備性測試會檢查每條註冊路由都在 spec 內。

## 研究記錄

`docs/research/` 有兩份帶數據的評估報告（hotword 有效性、MOSS token logprobs 與語者
錯誤偵測），附可重跑的分析腳本。做相關決策前先讀，避免重複已經否定過的方向。

`docs/speaker-attribution-architecture.md` 描述的是**目標架構**，不是目前出貨的路徑；
開頭有現況說明，改語者歸屬之前先讀那一段。

`experiments/` 是實驗工作區。**`runs/raw/` 整個被 .gitignore 排除**（約 49GB 的
`*.tar.zst` 輸入包與下載語料），進版控的只有 `SPEC.md`／`RUNS.md`／`configs/`／
`scripts/`／`tests/`／`runs/tables/`。要讓某個小檔進版控就別放在 `runs/raw/` 底下——
那個目錄是整包排除的，git 不會遞迴進去，negate 規則對它無效（也是 `git status`
還能維持秒級的原因）。
