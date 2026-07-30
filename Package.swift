// swift-tools-version:6.2
import PackageDescription

let package = Package(
    name: "MilkTranscribe",
    platforms: [
        .macOS("26.0")
    ],
    products: [
        .library(name: "MilkTranscribeData", targets: ["MilkTranscribeData"]),
        .library(name: "MilkTranscribeCore", targets: ["MilkTranscribeCore"]),
        .library(name: "MilkTranscribeEngine", targets: ["MilkTranscribeEngine"]),
        .library(name: "MilkTranscribeRemote", targets: ["MilkTranscribeRemote"]),
        .library(name: "MilkTranscribeServer", targets: ["MilkTranscribeServer"]),
        .executable(name: "milk-transcribe", targets: ["MilkTranscribeCLI"]),
        .executable(
            name: "mask-diarization-benchmark",
            targets: ["MilkTranscribeDiarizationBenchmark"]),
    ],
    dependencies: [
        // MOSS 的 prompt 與 token logprobs 支援目前只存在於這個 fork。
        //
        // 刻意釘 revision 而不是 branch：branch 會移動，`swift package update` 會
        // 無聲換掉推論行為（hotword prompt 的送法、logprob 的定義），而
        // docs/research/ 裡的評估數據全部綁在這顆 commit 上。
        // 升級步驟：改下面的 revision → `swift package resolve` → 重跑
        // docs/research/token-logprobs-analysis 的腳本確認結論沒變。
        // 對應 branch：feat/moss-prompt-and-logprobs
        .package(
            url: "https://github.com/JacobLinCool/mlx-audio-swift.git",
            revision: "68bea816141237ad7551b971c0b84d0f5774407e"
        ),
        .package(
            url: "https://github.com/groue/GRDB.swift.git",
            from: "7.11.1"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift",
            from: "0.30.6"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift-lm",
            from: "3.31.3"
        ),
        .package(
            url: "https://github.com/huggingface/swift-huggingface",
            from: "0.8.1"
        ),
        .package(
            url: "https://github.com/huggingface/swift-transformers",
            from: "1.1.6"
        ),
        .package(
            url: "https://github.com/swhitty/FlyingFox.git",
            .upToNextMinor(from: "0.27.0")
        ),
        .package(
            url: "https://github.com/ddddxxx/SwiftyOpenCC.git",
            exact: "2.0.0-beta"
        ),
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            .upToNextMinor(from: "0.15.5")
        ),
    ],
    targets: [
        // 資料層：只依賴 GRDB，CI 可測
        .target(
            name: "MilkTranscribeData",
            dependencies: [
                .product(name: "GRDB", package: "GRDB.swift")
            ]
        ),
        // 核心層：domain 邏輯、pipeline、engine protocols。無 MLX 依賴，CI 可測
        .target(
            name: "MilkTranscribeCore",
            dependencies: [
                "MilkTranscribeData",
                .product(name: "OpenCC", package: "SwiftyOpenCC"),
            ]
        ),
        // 引擎層：唯一接觸 MLX / mlx-audio-swift 的 target
        .target(
            name: "MilkTranscribeEngine",
            dependencies: [
                "MilkTranscribeCore",
                "MilkTranscribeData",
                .product(name: "MLXAudioSTT", package: "mlx-audio-swift"),
                .product(name: "MLXAudioVAD", package: "mlx-audio-swift"),
                .product(name: "MLXAudioCore", package: "mlx-audio-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Transformers", package: "swift-transformers"),
                .product(name: "FluidAudio", package: "FluidAudio"),
            ]
        ),
        // 遠端運算 client：只依賴 wire/domain contract，不接觸 MLX。
        .target(
            name: "MilkTranscribeRemote",
            dependencies: ["MilkTranscribeCore", "MilkTranscribeData"]
        ),
        // HTTP API：前後分離的 server 端（無 MLX 依賴，CI 可測）
        .target(
            name: "MilkTranscribeServer",
            dependencies: [
                "MilkTranscribeCore",
                "MilkTranscribeData",
                .product(name: "FlyingFox", package: "FlyingFox"),
                .product(name: "FlyingSocks", package: "FlyingFox"),
            ],
            resources: [.copy("Resources")]
        ),
        // headless CLI：無 UI 驗證用
        .executableTarget(
            name: "MilkTranscribeCLI",
            dependencies: [
                "MilkTranscribeCore", "MilkTranscribeData", "MilkTranscribeEngine", "MilkTranscribeRemote", "MilkTranscribeServer"
            ]
        ),
        // 可重現的一小時 speaker diarization 驗證工具；與產品共用同一個 engine。
        .target(
            name: "MilkTranscribeDiarizationBenchmarkKit",
            dependencies: ["MilkTranscribeCore", "MilkTranscribeEngine"]
        ),
        .executableTarget(
            name: "MilkTranscribeDiarizationBenchmark",
            dependencies: ["MilkTranscribeDiarizationBenchmarkKit"]
        ),
        .testTarget(
            name: "MilkTranscribeDataTests",
            dependencies: [
                "MilkTranscribeData",
                .product(name: "GRDB", package: "GRDB.swift"),
            ]
        ),
        // 測試 target 的 dependencies 一律寫全：debug build 會對整個 graph 打開
        // testability，所以少宣告也編得過——直到有人改成 release 測試或加上
        // `--explicit-target-dependency-import-check error` 才會突然爆炸。
        .testTarget(
            name: "MilkTranscribeCoreTests",
            dependencies: [
                "MilkTranscribeCore",
                "MilkTranscribeData",
                .product(name: "GRDB", package: "GRDB.swift"),
            ],
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "MilkTranscribeEngineTests",
            dependencies: ["MilkTranscribeEngine"]
        ),
        .testTarget(
            name: "MilkTranscribeRemoteTests",
            dependencies: ["MilkTranscribeRemote", "MilkTranscribeCore"]
        ),
        .testTarget(
            name: "MilkTranscribeServerTests",
            dependencies: ["MilkTranscribeServer", "MilkTranscribeCore", "MilkTranscribeData"]
        ),
        .testTarget(
            name: "MilkTranscribeDiarizationBenchmarkTests",
            dependencies: ["MilkTranscribeDiarizationBenchmarkKit"]
        ),
    ]
)
