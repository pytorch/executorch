// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261228"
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
    "sha256": "e667e2ea066b5401369a90b777b72eb0f426413180db1a7d6c0fc2d6d10ada6f",
    "sha256" + debug_suffix: "91a5658b96200884f160dc7e9121a94ea5ca59d97ed8b5817ba0f69f79afe6a9",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "b41944d6d472e9ab2f00d05b2ba297d9abc3f17cd61686861d0ea732044cb8ec",
    "sha256" + debug_suffix: "20d9835c0923bc3856448149e7e1b67ef2e86c345da1922a5f275d44f42eb0c1",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "d0b4839d18288c5d800510fcac60768bf3f6b82f27f4e270adcec56d60e56855",
    "sha256" + debug_suffix: "b532122290d12c86dd17971370b2ea978d7c6617df6d72338349346c393a2dcd",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "f5fd316523dc91db04c9536bbc95107d7ecfbac0a885a61f66df1badbd4f7515",
    "sha256" + debug_suffix: "929a132f9364bb54fbba03a670e3ee0fa8a3eda6208e939329f51df8614bfb3d",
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
    "sha256": "72a0ed0327094c00ce38b27ce14f91f5a48b9ca489e6996e9bf191f31b8ccac5",
    "sha256" + debug_suffix: "f3233cd4840905fdce7e6bb904a68029f18e5df45b8a657674ee726917dd3538",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "a0072d3ea3a405ab5ad4ffab27b6e34eeeea16e2ed7f889b7bd9a382bf4025b2",
    "sha256" + debug_suffix: "f5c446c89e66f8c9349c9b1c67b2bba13fa65e362b8beec424dc518aec0677c5",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "99c548b55b3312e263900b9404c3317c95e10e6200a9ec29c7d10f344d776529",
    "sha256" + debug_suffix: "19bc6f119793da7ba8032b3f94d5ac6f2cc8950b6d408209df9cd69f265f34b9",
  ],
  "kernels_optimized": [
    "sha256": "0930ccc69db4658ba4d8c10b25be650d5ebfc4c1ba6614e9607c9340427634c2",
    "sha256" + debug_suffix: "18c1f730c131ca3f69975c793fc8c3d7a5bf80cf8ec286e4902bb90512ccba83",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "daca00ebd3d7b2523efcb9ce55069293f02db388dc0720e32e484858da7d6481",
    "sha256" + debug_suffix: "6ff0e9478cb157a255f7221ed1d7af7f576b83055709c4f2f8ad2783b3bb17bb",
  ],
  "kernels_torchao": [
    "sha256": "fd337110a7b5d649d502819b16945a7ee41b80675900cb75b1aa9886448996f1",
    "sha256" + debug_suffix: "b6025a4f38a1d2707ffa8af1046ccdffc4a4d9b875727ad22412a0af3b0620a9",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "25d6a1f8d7dca31ebe3b23a40d4ff6f87bfb2eaffa3b12c5d467077ab6d0f5ca",
    "sha256" + debug_suffix: "0067ab0cdaf592b2a59f9a9aefe5d2e6d0584dcb80da2adce00fd42fc815da1e",
  ],
  "threadpool": [
    "sha256": "675ad076b9785a933c4c95af980f2d12f4702f0fe2f5441d4e3cd27cfe937411",
    "sha256" + debug_suffix: "44d95bec31a472b03e0c91830f5d01a11f7f031cac041fc7e2cb425b8b75704d",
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
