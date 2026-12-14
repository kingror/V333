// swift-tools-version: 5.9
// Pure-Rust H.265 / HEVC Swift Package Wrapper — Created by RORN (Neeraj Ror)

import PackageDescription

let package = Package(
    name: "V265Hevc",
    platforms: [
        .iOS(.v15),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "V265Hevc",
            targets: ["V265Hevc"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "HevcCodec",
            path: "../../HevcCodec.xcframework"
        ),
        .target(
            name: "V265Hevc",
            dependencies: ["HevcCodec"],
            path: "Sources/V265Hevc"
        ),
    ]
)
