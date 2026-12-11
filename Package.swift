// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.7.0.20261211"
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
    "sha256": "9b0f2827d7b71a2ee79f51a0e87f60d286eab79a0f3b74e43215a5576c714494",
    "sha256" + debug_suffix: "9b96105485809344ab627913e92fa604c57862fecd4d1ef7cb57ce2ecc7eba17",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "1c9824c47a070d36a80355978d48df633a8b8279af03f95c5c2052df10b366df",
    "sha256" + debug_suffix: "b6510ed5c384a3cc10841031d92500f2699705d4539d8907431e0b38e514070c",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "ba8bc6159876965aa84d16a6a2dc3375fa9ccf69ff7a9da715d6b37f4706725f",
    "sha256" + debug_suffix: "4cc4c677a16c50114b99a294d0d2ca7395117f527f3f6d4e4082c99081dbeb5f",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "85333e2b1ce999c9053b8f435cc59ba3e3a669618e817c3d12bb685a4ec2e073",
    "sha256" + debug_suffix: "51cf1705f21918e45f556b2027c54f169c7dbb90ffc1f40a311efecef5ad6829",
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
    "sha256": "de9cfdaf4dc2ccf5ed7cf64676c8347d75ea949c02cc6ad3e2b0afd3e78884f4",
    "sha256" + debug_suffix: "be6df9d88e1d98ef46a045bcef62faf3d27805fc1ccbdbc6d8aa3a53751aa292",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "4ccddff70b4802a9785e92d05511d0a8f308617e1eab8ed53e0afb68e9cce99d",
    "sha256" + debug_suffix: "252df45f9f5b1695b7233393460fad8770b4d36df856620516dc42be5f38ab36",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "e39ef7555de49c7de892165b8e23d6b864972d735cd432bd7729293a8c7f8922",
    "sha256" + debug_suffix: "3e86ff80301174c4582ec21696030807db0ae2121b1fa2fd241de2140a652a1c",
  ],
  "kernels_optimized": [
    "sha256": "15e40240f99c7e175a4be88f0ea8d9522a09b2b1371ab77053bb6dad845bf741",
    "sha256" + debug_suffix: "26f96bab2e0e8aa647daf9363d6a9af7906ed0d04096fd4a2504de6bde3e0440",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "9b63ba63888da59d325e0e2fb8fd81e3a553d941ea98371d1ae7c5e0fd25665b",
    "sha256" + debug_suffix: "bce23b19e8a6ba92cab26d942c232cc5ced291696e1abe8606c2f2b413e7b2cf",
  ],
  "kernels_torchao": [
    "sha256": "3091e312e0214b9faa8530e0ceeb10f8886ceee3313cdc38c8e6adfa16ad6f88",
    "sha256" + debug_suffix: "b524e192994709f61de84ac3e90183e677c5dcf36b609d229bb8d9d521c38806",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "bb71e599c443d75e10c0e4149b627d853f5f24e222104a41987538a35e298200",
    "sha256" + debug_suffix: "df73a7e10f2a06f1d159b7af728090e716af09e8013d70d25fc6924f89afe0bb",
  ],
  "threadpool": [
    "sha256": "cf5c728eca86caaac7dc194e3e269ba894181691895f6852c0ed343f4b29f328",
    "sha256" + debug_suffix: "2077924bad1f5331ea6f699093031ceb43f64c4c39987d1efc1776bd567b275c",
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
