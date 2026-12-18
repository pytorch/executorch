// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261218"
let url = "https://ossci-ios.s3.amazonaws.com/executorch/"
let debug_suffix = "_debug"
let dependencies_suffix = "_with_dependencies"

func deliverables(_ dict: [String: [String: Any]]) -> [String: [String: Any]] {
  dict
    .reduce(into: [String: [String: Any]]()) { result, pair in
      let (key, value) = pair
      result[key] = value
      result[key + debug_suffix] = value
    }
    .reduce(into: [String: [String: Any]]()) { result, pair in
      let (key, value) = pair
      var newValue = value
      if key.hasSuffix(debug_suffix) {
        for (k, v) in value where k.hasSuffix(debug_suffix) {
          let trimmed = String(k.dropLast(debug_suffix.count))
          newValue[trimmed] = v
        }
      }
      result[key] = newValue.filter { !$0.key.hasSuffix(debug_suffix) }
    }
}

let products = deliverables([
  "backend_coreml": [
    "sha256": "448c6638ffeaa4b7f98309b2fb12a00f7aeb0b9b332da7b1c5f2a883fa04086f",
    "sha256" + debug_suffix: "a8f112630c38f9b6adb563449d806b1fff88697a63c2c2473665124a8e32beea",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "bbc0c8ceef7dc19a40cec89fb003180b9809b68d508723dba8b5ddf8e07a63ba",
    "sha256" + debug_suffix: "3b7131206ce7965252ad24d1e16ff4753df1c2796da19953389b1e953de04bf5",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "aa3dada0486c0a9254a0a5150d773abc75f77a5a0df97b48964dba4336ad1727",
    "sha256" + debug_suffix: "c9dfab67d20ab1a6cc3188a0105230e5227d5ab8a1fdfc208fb17d50c4802c43",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "50be32cd2205f8c2de17d61a7d1a523bac9a281fca1c0732f2a1a1258df152e0",
    "sha256" + debug_suffix: "fda6f308ca949fdc9cf1850f47b525ca3b15ac3158cc54014f79f64e1b72f68b",
    "frameworks": [
      "Accelerate",
      "CoreGraphics",
      "CoreImage",
      "CoreVideo",
      "Foundation",
    ],
    "libraries": [
      "c++",
    ],
  ],
  "executorch_dump": [
    "sha256": "cf8a55383b0bcc1942cf6a1497e5587c05cbef0e56389bb76c99283afb1a9bf1",
    "sha256" + debug_suffix: "6c0f9ab81860a1bf89fda3d6e3e1f0f4bf685c98f04ec888a509a064fdf14560",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "6aefabf7208ed8300c3323e2848d16b725690c6d0e8892ef8fd774247c19b820",
    "sha256" + debug_suffix: "2d6dc8fcd687a0d36dd01e34fe8714af87301edbbfccf38c7e5ca4af4543148b",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "b8893e91c0c4122a0ba5551b128a237133bfe3cbdd9811aa39bd14f23568eb55",
    "sha256" + debug_suffix: "4ffc2ff249be93fea35539c81ae34d724fca26d24af65124b6c85897d0b204de",
  ],
  "kernels_optimized": [
    "sha256": "67caefa2cac42d1b919e0289cb617186102e3e982e603c47c8403859e71f6a71",
    "sha256" + debug_suffix: "7c358e06794e5bdd0dc8f9f4f361c9b8bbab81679a0d6fec1e7abc0e95c90005",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "2c14383f36efad633d9c3b24b454776cf52723171e1feb25b0d176b458dc01a9",
    "sha256" + debug_suffix: "e864a91bd23a8c0a30393c5c6726ec7b0b3e917dac1ac5decee1121098f35fab",
  ],
  "kernels_torchao": [
    "sha256": "996ddd6edc84f8d0ae6a79db96912c0a3cda303bd66d2c0222acd9cf1876833d",
    "sha256" + debug_suffix: "0cb20e7195cc75b0a92769854ff45c5a91ac35e995ee37240daca3ac087d98af",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "e391ddf5c8b368e17f26d69d9d6c3b4f8479e3c23ac1f49fb993ede9a6f197bf",
    "sha256" + debug_suffix: "3794e3160f219db78a620b7b681003fadc751469e191963482c30b2be22900a4",
  ],
  "threadpool": [
    "sha256": "c411bbf2cdaa3dc82b96a88e5b5b55f1f276fd89923340571435f3ad2e49fdf4",
    "sha256" + debug_suffix: "3005ed8c2955604ea7fcff8a35b1dc36d44f289908e0d7c71ff78863a70554a3",
  ],
])

let packageProducts: [Product] = products.keys.map { key -> Product in
  .library(name: key, targets: ["\(key)\(dependencies_suffix)"])
}.sorted { $0.name < $1.name }

var packageTargets: [Target] = []

for (key, value) in targets {
  packageTargets.append(.binaryTarget(
    name: key,
    url: "\(url)\(key)-\(version).zip",
    checksum: value["sha256"] as? String ?? ""
  ))
}

for (key, value) in products {
  packageTargets.append(.binaryTarget(
    name: key,
    url: "\(url)\(key)-\(version).zip",
    checksum: value["sha256"] as? String ?? ""
  ))
  let target: Target = .target(
    name: "\(key)\(dependencies_suffix)",
    dependencies: ([key] + (value["targets"] as? [String] ?? []).map {
      key.hasSuffix(debug_suffix) ? $0 + debug_suffix : $0
    }).map { .target(name: $0) },
    path: ".Package.swift/\(key)",
    linkerSettings:
      (value["frameworks"] as? [String] ?? []).map { .linkedFramework($0) } +
      (value["libraries"] as? [String] ?? []).map { .linkedLibrary($0) }
  )
  packageTargets.append(target)
}

// The MLX Metal kernel libraries, one per platform slice, shipped as a single
// resource bundle both MLX products share. Kept out of the generic loop above so
// there is one bundle (executorch_backend_mlx_resources.bundle) rather than a
// separate debug copy, and so the release and debug delegates resolve the same
// name. Each slice's MLX binary asks for its own mlx-<slice>.metallib.
//
// The release job commits all three files before publishing, so they are declared
// unconditionally. A missing one is only reported at package-resolution time and
// does not fail the build, so the release job has to assert they arrived.
let mlxMetallibSlices = ["mlx-ios", "mlx-ios-simulator", "mlx-macos"]
if products.keys.contains("backend_mlx") {
  packageTargets.append(.target(
    name: "backend_mlx_resources",
    path: ".Package.swift/backend_mlx_resources",
    resources: mlxMetallibSlices.map { .copy("\($0).metallib") }
  ))
  for suffix in ["", debug_suffix] {
    if let index = packageTargets.firstIndex(where: {
      $0.name == "backend_mlx\(suffix)\(dependencies_suffix)"
    }) {
      packageTargets[index].dependencies.append(.target(name: "backend_mlx_resources"))
    }
  }
}

let package = Package(
  name: "executorch",
  platforms: [
    .iOS(.v17),
    .macOS(.v14),
  ],
  products: packageProducts,
  targets: packageTargets
)
