// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.7.0.20261210"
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
    "sha256": "c7681f37c290bc0892d43c56d1357da00fa7a6ac8479361b87fec6597a149538",
    "sha256" + debug_suffix: "619025e5743cd0a9664bb54372b1757bfe7aa9cc95196a19165eebf791205d02",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "f2618fba69d6a85de3c49a383d398f8d1343dc3d3cc6a245943e4e60f6910ebf",
    "sha256" + debug_suffix: "647aa9758ee5f483f4d27a74c710132a9bd66cca14a728ef5b98f422ad5282e0",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "c86a41ed592af715390e1bd1affcdae3dea7cf5f90bb2eccf9ad7f5a718ae848",
    "sha256" + debug_suffix: "d1767a49658f90d16e0b9d2b6caf6dda9392aa2a0f4d8a2322b3ab02d1bb4eee",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "8f7ecdacbeeb454c56a03b6e607d9a220cd3511d7adaacdb01564c2e6012aa45",
    "sha256" + debug_suffix: "e96bd11726a081294b2c8b11d180d78c1ebd4e52fe96a4b962b4334b4cdfdcbd",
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
    "sha256": "ff3be47342ba0ae75fd844dc6bd53405bf72e367e56a5c8304966d037e14b18a",
    "sha256" + debug_suffix: "34bf066adfb9f13528e22dd05d27fa1042e57fc49b1a130bfc1206eb228a28ef",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "93da54c2393d8ea064dccfcb28257d1e03ea99cf91225937d2d6a9940ffa1adf",
    "sha256" + debug_suffix: "01c6103277d5af7d68b1589aabffebe34c70e24bef40f89fd1c82da6ad5bc8e9",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "63e81ee8f61e8359717b721f11645881a23da0cd4d6d11fa9e5c4eb7647ab929",
    "sha256" + debug_suffix: "cd9e4ece35b5d38eacb015c2a7604f7e85abc4132af7ee81c0fc3d43d2bdb703",
  ],
  "kernels_optimized": [
    "sha256": "19fd81faeed28b422a439804cc3560f0250c52010b9a3251bde4ffe862c4895f",
    "sha256" + debug_suffix: "6819dbd9a1221ef3f7b8f8d504fdf0a9fac2580b13095a24d280df94f2482b7e",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "8dedcfca42c62fd254b63d737e256f805fcc2706da55cd44fc4b870497341531",
    "sha256" + debug_suffix: "3fd9c9d36e7936aa1fc3ffe1d55a1c46cc3c84df3251d7a1dec93ba8b58cc802",
  ],
  "kernels_torchao": [
    "sha256": "1d0f2a77567cf9b2187b6e76e6bf3860441a99ec79d9cb89efbf1aa77bed8c0c",
    "sha256" + debug_suffix: "c806d32365b537e4dbcae49a23ef23d4100e426106dba9d6a7811379bfc10007",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "02fc62db1efb547f8097013cd40c3b99f6d4ccad1c5056d64a4943bcaba9f438",
    "sha256" + debug_suffix: "ea699881022e14a3b81728b60ba98a31463504ca9e317f3bd01feffa3cb64ff7",
  ],
  "threadpool": [
    "sha256": "01313a69bad9e481c35fcecca027404813a59cf7b584540a02fe83baa30eeab1",
    "sha256" + debug_suffix: "d444053a5c679cffc10f14c0af470a50b8341daa3b1de384c0955af6d3e59aa5",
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
