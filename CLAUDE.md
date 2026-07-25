# MASK

本機端的錄音轉錄與語者辨識 app（macOS）。SPM package ＋ `Apps/Mask`（xcodegen 生成的薄殼 SwiftUI）。

## 建置

```sh
make app      # 建 macOS app（xcodegen + xcodebuild）
make install  # 建置並安裝到 /Applications
make cli      # 建 .build/release/mask（會自動補 mlx.metallib）
make test     # swift test（無 GPU、用 mock 引擎）
```

`xcodebuild` 的輸出用管線接時退出碼會被吃掉——判斷成功要看 `** BUILD SUCCEEDED **`。

在 MaskData／MaskCore 的 struct 加欄位後若 `swift test` 出現 SIGBUS/SIGSEGV 亂炸，
那是 incremental build 的 layout 偏移，`rm -rf .build/arm64-apple-macosx/debug` 即解，
不要去追程式碼。

## 架構

```
MaskData    GRDB／schema／repositories（不依賴上層）
MaskCore    domain 邏輯、pipeline、服務 facade（無 MLX）
MaskEngine  唯一接觸 MLX / mlx-audio-swift 的層
MaskServer  FlyingFox HTTP API
MaskCLI     headless 驗證用
Apps/Mask   SwiftUI 薄殼——UI 與 HTTP handler 都打 MaskServices facade
```

前後分離的原則：**UI 不直接碰 repository**，一律走 `MaskServices`，這樣 API 與 app 行為必然一致。

## 語者資料模型（三層）

```
segment ──clusterId──▶ speaker_cluster ──personId──▶ person
   │  clusterAssignedBy         │  assignmentMethod        │  centroid ← voiceprints
   │  ∈ {auto, manual}          │  ∈ {auto,suggested,manual}
   │  suggestedClusterId        │  displayLabelOverride
   └─ textRaw/Processed/Edited  └─ displayLabel（S01…）
```

- **segment→cluster**：這句話是誰說的（錄音內身分）
- **cluster→person**：這個錄音內語者是哪個真人（跨錄音身分）
- **person**：跨錄音 identity，centroid 由 voiceprints 累積

## 核心不變式：人工結果永遠贏過自動結果

這是「敢積極自動化」的前提——**任何自動流程都不得覆寫人工編修**。

實作上靠兩件事，且**在 SQL 層強制**，不是靠應用層自律：

1. 自動寫入一律帶條件：`assignSegmentsAuto` 的 UPDATE 帶 `WHERE clusterAssignedBy = 'auto'`。
2. 清除前先排除人工痕跡：`deleteNonManualClusters` 保留
   `assignmentMethod = 'manual'`、**被人工段落引用的**、以及 **`displayLabelOverride` 非 null（人工改過名）** 的 cluster。

顯示優先序同樣是人工優先：
- 文字：`textEdited ?? textProcessed ?? textRaw`（`SegmentRecord.displayText`）
- 語者名稱：`displayLabelOverride ?? displayLabel`（`SpeakerClusterRecord.effectiveLabel`）

**新增任何自動化流程時，必須先確認它不會蓋掉這些欄位。** 加了新的人工可編修欄位時，
也要同步加進 `deleteNonManualClusters` 的保留條件，否則重跑辨識會靜默清掉使用者的編修。

### 提案（suggestion）不是指派

`segments.suggestedClusterId` 是「系統懷疑這句其實是別人說的」，刻意與 `clusterId` 分開存：
提案**不動現行指派**。接受提案才寫入 `clusterId` 並轉為 `manual`；駁回則保留原指派但同樣
轉為 `manual`（避免下次又被提案打擾）。

## 人工可編修的項目

| 項目 | 入口 |
|---|---|
| 片段文字 | `PATCH /v1/segments/:id`（textEdited；null 還原） |
| 片段語者 | `PUT /v1/segments/:id/speaker`（clusterId；null 解除） |
| 語者提案 | `POST /v1/segments/:id/speaker/suggestion`（accept: bool） |
| 片段時間 | `PUT /v1/segments/:id/timing` |
| 語者改名 | `PATCH /v1/speakers/:clusterId`（label；null 還原） |
| 新增語者 | `POST /v1/recordings/:id/speakers` |
| cluster→人物 | `POST/DELETE /v1/speakers/:clusterId/assign` |
| 人物名字/別稱/配色 | `PATCH /v1/persons/:id` |

## Hotword（場景詞彙表）

每段錄音都屬於某個場景；`collectionId` 為 null 一律解讀為**預設場景**
（`CollectionRecord.defaultId = "default"`，開機 `ensureDefaultScene()` 冪等 seed）。

`HotwordPromptBuilder` 把「場景人物的名字＋別稱」∪「詞彙表啟用集」組成 MOSS 的
`Hotwords:` prompt，由 `JobOrchestrator` 注入 `options.prompt`。詞彙表可存無限筆，
但只有啟用集（pinned 全上＋非 pinned 依新到舊補到 100）會送進模型。

**逐字 hotword 才有效**；純語意的背景描述無效（已實測）。

## Agent 介面

`.agents/skills/mask-api/SKILL.md` 是給外部 agent 的使用說明。
`GET /v1/collections/:id/context` 一次交出整個場景（成員、詞彙表、實際送出的 prompt、
所有錄音與逐字稿）——**刻意不做 server 端搜尋/過濾**，呼叫端自己用 jq 切。

改動 API 時記得同步 `Sources/MaskServer/Resources/openapi.json`，
完備性測試會檢查每條註冊路由都在 spec 內。

## 研究記錄

`docs/research/` 有兩份帶數據的評估報告（hotword 有效性、MOSS token logprobs 與語者
錯誤偵測），附可重跑的分析腳本。做相關決策前先讀，避免重複已經否定過的方向。
