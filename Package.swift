// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261217"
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
    "sha256": "9260c90e3658d539c8f40e4eab1bbc6b51452632d6fd50adf025ffaf8dbc1bec",
    "sha256" + debug_suffix: "5179bb2186acc29c07308d94a0c793ec402be94695f7742aa73fc7cd91c8c036",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "54b6a24ad65cdcbd623245bf7d47fe9e9f61c669cbe0ab87d84802bfe87468b7",
    "sha256" + debug_suffix: "8ad0aed17c20356f255b01b98822da46035a82282e45eaa48e9b2c69dab84b1d",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "950787904661d3c6035fd483c9cd83d2915ecd6bec31eac212209a31c5914e18",
    "sha256" + debug_suffix: "2b034c1df963aea185278b4487d6afe322d1ed93c6126065d95030be00492024",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "b3fcc7752df9aadac9d073d23262c83bf256085ee6780a3ec6776645d3ce40c3",
    "sha256" + debug_suffix: "79338794fe9db01f0efb35e1d27b689c119509a64b356bfc0be9a21bbbc0b9d5",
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
    "sha256": "e0ea97669b257687f892f31ba4364ca62d0a237e29ad33a89e099bc186c79a1b",
    "sha256" + debug_suffix: "b58973bd9da0574e08ba6cc1bd7c2c8ffd88b022fca26d6cae41264a85247f89",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "09c821b0122688d917af80c97e22be31ed45e2ef3e95a84303743819f1a69215",
    "sha256" + debug_suffix: "6d15d1d87c6a8935ebeba1c42040fe061078f9a0bd99454800f8f61a298ecb79",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "83e6a491305200b631799081e577b1bc141a45c735e494c35b1115eae943dcaa",
    "sha256" + debug_suffix: "9364d7252bea09d4c864d9259a8dc198156388c3da568a14ea907d6633e67844",
  ],
  "kernels_optimized": [
    "sha256": "c9372750682a20f7368131868b2e0cfd9c3e4a369d4ad91d4531934c4b4643f4",
    "sha256" + debug_suffix: "997ef42812e1cb3e5856ce73469247a9751c269fa050cea9b7c36a67b93fcdf7",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "2b34664da3096465e0a7e27570de943ac753dca08de103e7d1d486d1fd34c8cc",
    "sha256" + debug_suffix: "8951a334660fb1a8e3f909cfbed227bcd1cf8deb33e186f3fb664fbcd05a25f1",
  ],
  "kernels_torchao": [
    "sha256": "18c9780c82eaae7d045caca4e9ae923a6d41a3bb23ca08afedb43859d3b5091a",
    "sha256" + debug_suffix: "c7335b5b354818cee4cbf7139da2b9ae1c7fb20cc01002ee34de5de2d76d5ddc",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "6bc905530bcbdb7c3a77e5676c29a5361a6077493b7835c11b074fce701a432d",
    "sha256" + debug_suffix: "769173e9754f71cdc65047fabaadb29e6a80c407aff644df71df6074073db5a9",
  ],
  "threadpool": [
    "sha256": "aad313b3190befe57e00c15df6cdf372c5497538b63ae3344053bde2274709b2",
    "sha256" + debug_suffix: "5bfd2a984de0b305a246a0d1e10970dd6f6b5180c2acfde941e90afdfde97368",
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
