// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261216"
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
    "sha256": "1a02ece7f62e383b11e5598bd12b569f1476081657da460a0bceeaf0a4caa171",
    "sha256" + debug_suffix: "8a43abfc7e01e5df21b4e20b07e8130f9af94749bd65a1720b61f9ffad232cd8",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "8ec01be7bfe8bcbba4c68427329c79509201f427ebfa2a44d02a694242dc1eaf",
    "sha256" + debug_suffix: "5ab49f035f5b6a36f9214c707cc988ba9b5ae66f7e84496a9c1daee88d694adc",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "4e739f8cc80f6ab7a9ed5aa9b2da8d4e073253793dfa30e92cd2e8208aa20a56",
    "sha256" + debug_suffix: "384b8b3183abb12d0c54ba051f98981f31a96ba6c07041e83b8e54cd9e400a6c",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "c386e8ed9e2fa01625268dd5cbdce0a413c8d875eb9d72bc645be80a8fd64c50",
    "sha256" + debug_suffix: "516d2630fd1a09ea37aa6dfc9924f1d750fcc8d285e86ac064f2f3ed01a95a4f",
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
    "sha256": "c3bdcf20dc48e23e1e03ac00445e7ad171a54ada7f976abfcaa501074fcefc1e",
    "sha256" + debug_suffix: "c0e5951a88867c8a768a5d504d843ebc9220eccfa57bbcef1099dcfca572fbfa",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "d5ac1dbb6c26df0151cf01e3bee5d9fb83739ef6835efdfa8ef64d2b488b3a61",
    "sha256" + debug_suffix: "cdd2cb967f4f7d724b7ba512e2786935bac5c0435b1625727800309e4df47a1f",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "9df030f72e289cd9cc9770128a7e83e68d45f743ddc014ff9119f9f2e6fa3a16",
    "sha256" + debug_suffix: "884dea96174f72e248a6ede269a9bc4438642de04b8caa14fa87a7b7d15ce962",
  ],
  "kernels_optimized": [
    "sha256": "f3252d9b305bb4570c8adf3873edf7d9a6d57274f304a56d2060398d15803e5b",
    "sha256" + debug_suffix: "d57020f562d8c57051df92692a749bf97cc464b31d2cd629f0517d2835214f60",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "f8ee3d15b47f658d634f05d8d2971308a7f0fc7696765b68f38860fd361ab4e6",
    "sha256" + debug_suffix: "f236e0f4a46e2076d9e62e9978a521f199ab1c8037f611c82a73b5e7983d3eb9",
  ],
  "kernels_torchao": [
    "sha256": "b8f8b2e67c05aef72e7635a38565f46cf4c826b7790b519a2d2805a05b97dc30",
    "sha256" + debug_suffix: "8c2cbfa72c0d124e99f597bec25c12cdbf7b4c6f3746450d84dd287353d69c49",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "464f781bf11e52a8bc4f7cfaebe2c230871f8fb4ce0d61318a87755033222e17",
    "sha256" + debug_suffix: "93b625ac99cdde0b49ee8853c4bbe77420f727e9505748393a6f0d47077c6e80",
  ],
  "threadpool": [
    "sha256": "fcde4fdb9d4632916d219cc91c87808ddc5247c9ed85999172f5ee7b5a552c7c",
    "sha256" + debug_suffix: "6d7548c5be33ce22e193a3b2ca85c4ee5f6fc0f73ef0eea53dbd6410365e7d07",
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
