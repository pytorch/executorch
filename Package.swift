// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261219"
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
    "sha256": "4efdd3d543aa48c15b6691b90f10215b4817ce1c9c720e81ac34ac4450a18071",
    "sha256" + debug_suffix: "2333d611fceea2193ac44cc617a78f428935e0005ab0a7ce70889dc7b81b8f8f",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "0c20a17bbed1c7623c91322723986dc0d999a6ecbb2c202f95f543df3764eaa8",
    "sha256" + debug_suffix: "5a9a86d75ec12da732e98560587650a4f3a93c712643685b260ed25c258f047d",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "f80257fe372f2a333a2d728c70de56d517ab5ac47e037654a0619ca9d1e2f70f",
    "sha256" + debug_suffix: "07d3c874521859dc9a5b7e97e1fbd3ab3b7324d75e0e859284b649202fc7f5bc",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "45a52a1ad1d07882e798dc8a5415216fbe7ea35a1c7d9ae767ae4f05eb9d2710",
    "sha256" + debug_suffix: "127b8a8626f40e0efb4d97649061a0ce84a3fde264856c983e8708897c05c25c",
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
    "sha256": "5a1067cb07c40c5c9aa1a331923ce285e54a8bd1570b4a459359c24349023c45",
    "sha256" + debug_suffix: "53507f0195575ba3b84e66246ba9a992dd9ca67ba48ce8c32529354a274657f8",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "f958d1a5671237553c71ba6eea65e9ac92fae5206c929ccd0bd7a9b4df3e755c",
    "sha256" + debug_suffix: "40db3f22cbde45c4127b3457bd6d04ce9e84d65c4aeb6910153adb66e34f21f3",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "ae711a74e403a4a769e1e3e64b555cf309e468906b21469890f60fea2152aa67",
    "sha256" + debug_suffix: "72753f20250b441985b0b111d82365eed5d74141a3f1e1b83420e6b729cd4ef6",
  ],
  "kernels_optimized": [
    "sha256": "43fd7c2575636169c11d432a23a849926719784a854312e294c037c7ae05dc0d",
    "sha256" + debug_suffix: "4f02529df4e44312dffd1a9736bdde06bdbe6f5a1aa1173414485686277cb446",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "cf50f322259e8c3c1233c8c72cc4eae440c6a2db8cc1e554fe1e6126583aefb8",
    "sha256" + debug_suffix: "d733366a45c030001f66355d814b6234598585e275a3b37a479db214acde4a1f",
  ],
  "kernels_torchao": [
    "sha256": "83c67f2c1e9660027db003494cb238134b49d12e5731865e67cf9a3699c6c1c8",
    "sha256" + debug_suffix: "b37a876900176e7784313cdeeaa7f7a3f0b8529ce8e79ed1e25a7965f952afb1",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "e86902049188a3c0added3210ffafc7db8a63af2c756a89dbbee0182dec4b783",
    "sha256" + debug_suffix: "ce3a80b596127fbb5a411865d05e6201d596aea12fa515c956f6a17144b0a9dd",
  ],
  "threadpool": [
    "sha256": "a7684b25f86539413e8fae696156d5671cd8a6e2cfb9780132d0b50360778d0d",
    "sha256" + debug_suffix: "559fb0aafcf9e38c0c33289d9a7795ab0f3da03f9bfa4c8a1646b7eb5a01ca2e",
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
