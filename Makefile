# MASK — 建置與安裝
#
# 常用：
#   make app       建置 macOS app
#   make install   建置並安裝到 /Applications
#   make run       建置並開啟
#   make cli       建置 CLI（含執行所需的 metallib）
#   make test      跑測試
# 看全部：make help

SHELL := /bin/bash

# ---- 設定 ----
APP_DIR       := Apps/Mask
XCODEPROJ     := $(APP_DIR)/Mask.xcodeproj
SCHEME        := Mask
CONFIG        := Release
# 固定 derivedDataPath，讓產物路徑確定；DerivedData/ 已被 .gitignore 忽略
DERIVED       := $(APP_DIR)/DerivedData
PRODUCTS      := $(DERIVED)/Build/Products/$(CONFIG)
APP           := $(PRODUCTS)/Mask.app
INSTALL_DIR   := /Applications

# CLI 執行需要 mlx.metallib 與執行檔同目錄；SwiftPM 不產這顆，
# 從 Xcode 建置的 mlx-swift_Cmlx.bundle 取得。
CLI           := .build/release/mask
CLI_METALLIB  := .build/release/mlx.metallib
CMLX_METALLIB := $(PRODUCTS)/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib

XCODEBUILD_FLAGS := -project $(XCODEPROJ) -scheme $(SCHEME) -configuration $(CONFIG) \
                    -derivedDataPath $(DERIVED) \
                    -skipPackagePluginValidation -skipMacroValidation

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
	swift test

.PHONY: metallib
metallib: ## 把 mlx.metallib 放到 CLI 執行檔旁（缺了 CLI 會噴 Failed to load metallib）
	@if [ -f "$(CLI_METALLIB)" ]; then \
	  echo "metallib 已就緒：$(CLI_METALLIB)"; \
	elif [ -f "$(CMLX_METALLIB)" ]; then \
	  cp "$(CMLX_METALLIB)" "$(CLI_METALLIB)" && echo "已複製 metallib → $(CLI_METALLIB)"; \
	else \
	  echo "⚠️  找不到 metallib 來源，請先執行 'make app' 產生 mlx-swift_Cmlx.bundle 再 'make cli'"; \
	fi

# ---- App ----
.PHONY: generate
generate: ## 用 xcodegen 產生 Xcode 專案
	cd $(APP_DIR) && xcodegen

.PHONY: app
app: generate ## 建置 macOS app（release）
	xcodebuild $(XCODEBUILD_FLAGS) build
	@echo "已建置 → $(APP)"

.PHONY: install
install: app ## 建置 app 並安裝到 /Applications
	rm -rf "$(INSTALL_DIR)/Mask.app"
	cp -R "$(APP)" "$(INSTALL_DIR)/"
	@echo "已安裝 → $(INSTALL_DIR)/Mask.app"

.PHONY: run
run: app ## 建置並開啟 app
	open "$(APP)"

.PHONY: all
all: cli app ## 建置 CLI 與 app

# ---- 清理 ----
.PHONY: clean
clean: ## 清除所有建置產物（.build 與 DerivedData）
	swift package clean
	rm -rf .build $(DERIVED)

.PHONY: clean-app
clean-app: ## 只清 app 的建置產物（DerivedData）
	rm -rf $(DERIVED)
