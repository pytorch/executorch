// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261226"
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
    "sha256": "904c6d5fca544900a138a50e04bf48498817aa5f7512e780583f849eb63084fb",
    "sha256" + debug_suffix: "cabdd808430c1b14256fc89b05c585fd127c5d6a3b823857b3968fab3cb3b498",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "f73aa215753770a0ced5bf0d03d7c737ffed5bffd708b3a43f1012fbed02aba7",
    "sha256" + debug_suffix: "951df0fbe3c8665ac0d5f67ae851729f8a7f4970c8c9f51dadec4fcc8890ec58",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "7b163205f5f54a437ccfc87e7679c5dc5a1866a2d58ea5c807f1df507991b2cf",
    "sha256" + debug_suffix: "c83ab77033b43f47d0aef5f7c04c01baeb9be1b758dfc8de5ad47bc777baf152",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "252277f927f86af999f836f87eae50c4f644bc57447098ac88f5e6a8544a5032",
    "sha256" + debug_suffix: "0552ce0800c10994d2136aada003eb18a51d908cd1ff2b36d3f09e5cfa767045",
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
    "sha256": "64b25ec4d3046c5425f442c28aae055dc89eab2bf6cfb1469f82ad50f1f26a5b",
    "sha256" + debug_suffix: "e98adb49362bc32114272c145d026c59e4b400e03b5979a4e564dcc9f76cea02",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "9cdb4ab335be9811f190a835965aa23f9ab915afe88e17169b0944684782d6d6",
    "sha256" + debug_suffix: "f8c559fb31229f8f17121e1433e4b6c4274f4e93ae70231caca1c05395f4d1ec",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "3e4a6360b73a0f3f1b1547e72b7380a43deca426f3299f670a18f0d03aeaf58d",
    "sha256" + debug_suffix: "45ffea2f9470622f0b667b631c3dd652ff18d9694028145a473ec070303e2f1b",
  ],
  "kernels_optimized": [
    "sha256": "3599f09a2561a434e1a9907b179f6260b4afae90213ba5054e923ce1ac90fa3c",
    "sha256" + debug_suffix: "3bb4840220bbbf684cbd583bd4382cb2502051cd7f5b900fab30329896e8ed74",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "4f9055d302e453a15b67603f99dd41a90dd12bddadd1c0562cefb29f5868acd3",
    "sha256" + debug_suffix: "4401103a74ff36613bfea63bfff2df5aa24b6d4858d05372a5868290e29658c9",
  ],
  "kernels_torchao": [
    "sha256": "7e69356202ee35c375b45c7dae8ae0835703942945b7e98c775a0f7db44c09ba",
    "sha256" + debug_suffix: "55c4df6a696f11f1cdc532705a8da8dac17dfab539c021ba476898f2f5ae7b5a",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "743b84d82740b5036721daa5cef865f196e952d846832e9b19aa2bd484e1e1eb",
    "sha256" + debug_suffix: "a5c9bfbff2ef5154944f64962d077ec12d046cab7607f5a4cee48a04baaa1191",
  ],
  "threadpool": [
    "sha256": "fd58ab7ab4a3d473f4062c200fc90aa708e829398e06938c118ed485f2b9afd9",
    "sha256" + debug_suffix: "c5214d3741fdcdd7be5d30122bfb519cf24f7872c02b72c9fc332bca5b9807ee",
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
