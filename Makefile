# MILK Transcribe — 建置與安裝
#
# 常用：
#   make app       建置 macOS app
#   make install   建置並安裝到 /Applications
#   make run       建置並開啟
#   make cli       建置 CLI（含執行所需的 metallib）
#   make test      跑測試
#   make package   建立可發布的 ZIP / DMG
# 看全部：make help

SHELL := /bin/bash

# ---- 設定 ----
APP_DIR       := Apps/MilkTranscribe
CONFIG        := Release
# 固定 derivedDataPath，讓產物路徑確定；DerivedData/ 已被 .gitignore 忽略
DERIVED       := $(APP_DIR)/DerivedData
PRODUCTS      := $(DERIVED)/Build/Products/$(CONFIG)
APP           := $(PRODUCTS)/MILK Transcribe.app
INSTALL_DIR   := /Applications

# CLI 執行需要 mlx.metallib 與執行檔同目錄；SwiftPM 不產這顆，
# 從 Xcode 建置的 mlx-swift_Cmlx.bundle 取得。
CLI           := .build/release/milk-transcribe
CLI_METALLIB  := .build/release/mlx.metallib
CMLX_METALLIB := $(PRODUCTS)/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib

.DEFAULT_GOAL := help

.PHONY: help
help: ## 顯示這份說明
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

# ---- 套件 / CLI ----
.PHONY: cli
cli: ## 建置 CLI（release）並補上執行所需的 metallib
	swift build -c release
	@$(MAKE) --no-print-directory metallib

.PHONY: test
test: ## 跑單元／整合測試（不需 GPU）
	swift test --force-resolved-versions --jobs 2

.PHONY: metallib
metallib: ## 把 mlx.metallib 放到 CLI 執行檔旁（缺了 CLI 會噴 Failed to load metallib）
# 只要來源存在就無條件覆蓋。原本的寫法是「目的檔存在就跳過」，升級 mlx-swift 之後
# CLI 會繼續拿舊的 metallib——shader 與 Swift 端對不起來時的錯誤訊息完全不指向這裡。
# cp 一顆檔案的成本遠低於除錯那種問題。
	@if [ -f "$(CMLX_METALLIB)" ]; then \
	  cp -f "$(CMLX_METALLIB)" "$(CLI_METALLIB)" \
	    && echo "已更新 metallib → $(CLI_METALLIB)"; \
	elif [ -f "$(CLI_METALLIB)" ]; then \
	  echo "⚠️  沿用既有的 $(CLI_METALLIB)（找不到來源，無法確認是否為最新版）"; \
	  echo "    要更新請先執行 'make app' 重新產生 mlx-swift_Cmlx.bundle"; \
	else \
	  echo "⚠️  找不到 metallib 來源，請先執行 'make app' 產生 mlx-swift_Cmlx.bundle 再 'make cli'"; \
	fi

# ---- App ----
.PHONY: generate
generate: ## 用 xcodegen 產生 Xcode 專案
	./scripts/generate.sh

.PHONY: app
app: ## 建置並驗證 arm64 macOS app（release）
	DERIVED_DATA_PATH="$${DERIVED_DATA_PATH:-$(DERIVED)}" ./scripts/build.sh Release

.PHONY: scripts
scripts: ## 靜態驗證 release scripts、plist 與 workflows
	./scripts/check.sh

.PHONY: check
check: scripts test app ## 執行所有本機 CI gates

.PHONY: package
package: ## 建立並驗證 Developer ID / notarization 發布產物
	./scripts/package.sh

.PHONY: install
install: app ## 建置 app 並安裝到 /Applications
	rm -rf "$(INSTALL_DIR)/MILK Transcribe.app"
	cp -R "$(APP)" "$(INSTALL_DIR)/"
	@echo "已安裝 → $(INSTALL_DIR)/MILK Transcribe.app"

.PHONY: run
run: app ## 建置並開啟 app
	open "$(APP)"

.PHONY: all
all: cli app ## 建置 CLI 與 app

# ---- 清理 ----
.PHONY: clean
clean: ## 清除所有建置產物（.build 與 DerivedData）
# 不呼叫 `swift package clean`：它做的事情是刪 .build 的子目錄，下一行整個 rm -rf
# 已經涵蓋，只是多花一次 manifest 解析（還會跟正在跑的 SwiftPM 搶 .build 的鎖）。
	rm -rf .build $(DERIVED)

.PHONY: clean-app
clean-app: ## 只清 app 的建置產物（DerivedData）
	rm -rf $(DERIVED)
