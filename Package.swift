// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261214"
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
    "sha256": "6cb42477fc033d8ef0763908b49ecccef68dc6077d5ecb62eceff8c4f273b6fe",
    "sha256" + debug_suffix: "ab9640ea51e63d8747f2b826198e5ba0a03da16638952b44212eacfc90dd5e96",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "75aecb87e1d479c97f5621e5fc35bfed37154ac3a0becdcd9bac14bfd1bbb9ab",
    "sha256" + debug_suffix: "16a8e476428ea2b1fc6fec38f385cdf9ed1fda4b28b82c960d85855661325a9b",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "0e25deb041d0d0438cee8bba92a601be52243086d8bd527d8158e3093e335371",
    "sha256" + debug_suffix: "11670b8c82e24f0b016372a09fa62660e5616bcda98c694c078c6a3c83c89f34",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "6be478adf2fa11db58614959d82705cf6b089d0fa890bea4063ba1c43df2302e",
    "sha256" + debug_suffix: "a1dceee7d5a90fe1561eef91f830d0a1e4a2ad8e59b23ee14266dbcebd363513",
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
    "sha256": "ac007e52adb28c78ef28fcf47815be11618cdc4c3d09a0ee2443a02efd8d6d91",
    "sha256" + debug_suffix: "0fd8d7ad6bc4be2cb54a0cc5267be7c10b84ee3654a4e8591924a9f9171f2abe",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "543d485edce9826a17e6fed2f48ed6a632be9316aae2a1bbc6c5880168a41684",
    "sha256" + debug_suffix: "b481f786944b48e7bc1c7c5df7a5aa391104dae4b1ef54542e2a4678e1896308",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "516d33d7d2e25f0fef897eb561f24e8e4b3dd7c6e7c37953cf03093abf9cac9f",
    "sha256" + debug_suffix: "5deaef7ffbe85a18aca18a24e744f9ff45a9a4ca24cfcab29e93a35ce569cb68",
  ],
  "kernels_optimized": [
    "sha256": "3e6a6a2eedaeb88a14c32fdb5f87cd987c1078b465deebeb44c317cb0c71608b",
    "sha256" + debug_suffix: "18a68e9cf6202770dc357a5a37336d9705f84c69ea405e233ff50024b51b2542",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "a576600983cf60fb5153f70402da1710574ad95deed964ffe191d1311e0dcddd",
    "sha256" + debug_suffix: "3204f5b951188f3943458a50ef59847891f74a50b73fff5ff4beaa953ee13d83",
  ],
  "kernels_torchao": [
    "sha256": "a1621f326eecedec493c6568b4f991b9ed5373ae4636a265e52733dd46a25d34",
    "sha256" + debug_suffix: "e66bd7f6735aa5ca598299904051ce9d3614ceb59fa125a8c40754a5b2dfca17",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "792312097e642987acca7aee8ac1461e799b7d10e8ccd26cdc566ae057a6b86a",
    "sha256" + debug_suffix: "1d4385bfc0cffe76b7575401102b95aed11429487f664447b6d5acc7a71a606e",
  ],
  "threadpool": [
    "sha256": "d1c19d3410d36fe9f18d501f50deaf8bdb453e62bc3328405073f35b80759cff",
    "sha256" + debug_suffix: "8e4808e45c0fddbbc56929e55a2200eca3b2421ef7a559d52d0b520d3ffb5f7a",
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
