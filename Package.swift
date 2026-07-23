// swift-tools-version:6.2
import PackageDescription

let package = Package(
    name: "MASK",
    platforms: [
        .macOS("26.0")
    ],
    products: [
        .library(name: "MaskData", targets: ["MaskData"]),
        .library(name: "MaskCore", targets: ["MaskCore"]),
        .library(name: "MaskEngine", targets: ["MaskEngine"]),
        .library(name: "MaskServer", targets: ["MaskServer"]),
        .executable(name: "mask", targets: ["MaskCLI"]),
        .executable(
            name: "mask-diarization-benchmark",
            targets: ["MaskDiarizationBenchmark"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/Blaizzy/mlx-audio-swift.git",
            revision: "542fffacb3be8de47024b3b54888f71d72d46d30"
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
            name: "MaskData",
            dependencies: [
                .product(name: "GRDB", package: "GRDB.swift")
            ]
        ),
        // 核心層：domain 邏輯、pipeline、engine protocols。無 MLX 依賴，CI 可測
        .target(
            name: "MaskCore",
            dependencies: [
                "MaskData",
                .product(name: "OpenCC", package: "SwiftyOpenCC"),
            ]
        ),
        // 引擎層：唯一接觸 MLX / mlx-audio-swift 的 target
        .target(
            name: "MaskEngine",
            dependencies: [
                "MaskCore",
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
        // HTTP API：前後分離的 server 端（無 MLX 依賴，CI 可測）
        .target(
            name: "MaskServer",
            dependencies: [
                "MaskCore",
                "MaskData",
                .product(name: "FlyingFox", package: "FlyingFox"),
                .product(name: "FlyingSocks", package: "FlyingFox"),
            ],
            resources: [.copy("Resources")]
        ),
        // headless CLI：無 UI 驗證用
        .executableTarget(
            name: "MaskCLI",
            dependencies: ["MaskCore", "MaskData", "MaskEngine", "MaskServer"]
        ),
        // 可重現的一小時 speaker diarization 驗證工具；與產品共用同一個 engine。
        .target(
            name: "MaskDiarizationBenchmarkKit",
            dependencies: ["MaskCore", "MaskEngine"]
        ),
        .executableTarget(
            name: "MaskDiarizationBenchmark",
            dependencies: ["MaskDiarizationBenchmarkKit"]
        ),
        .testTarget(
            name: "MaskDataTests",
            dependencies: ["MaskData"]
        ),
        .testTarget(
            name: "MaskCoreTests",
            dependencies: ["MaskCore"],
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "MaskServerTests",
            dependencies: ["MaskServer"]
        ),
        .testTarget(
            name: "MaskDiarizationBenchmarkTests",
            dependencies: ["MaskDiarizationBenchmarkKit"]
        ),
    ]
)
