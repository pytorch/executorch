// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261222"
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
    "sha256": "21ddb5e23e4147dd4036d64f9e9fa8af7405495cfe9083599b0ab48712a03271",
    "sha256" + debug_suffix: "92007b75f4c9f99a77253178508087c9b50ba8b4ef921aa86c4f6b5bd3ee1059",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "e881afbae5afaaca29fd1b6972b05054ee96ac84eff2b2ca3a30272683fb66bb",
    "sha256" + debug_suffix: "eaac72d310e7591c63c12c5e0ae88674df01be0ae9e0aff879f3e51aff2d5c33",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "1c1b6121e0e39e48db1a300e520789431831ba7aa9e2a2681adc6a2504d87fbd",
    "sha256" + debug_suffix: "7344684dc61119a76acc34542f1f30bf694c4ef2602f307eaa8a5cb5c11e00d0",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "7f3293d3df822ace667f57085380ec29180c09aee1821b39d4bed3e972b1791a",
    "sha256" + debug_suffix: "33b2746352d097a59e3dae35bfbc9f885a2808d8f5ac20ded9ec6892ff34b744",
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
    "sha256": "94109c55484d2403d91b1a0b5f9c140b259baac9d3b37f3d660d3624b3f575f6",
    "sha256" + debug_suffix: "091bcb1f966abb6e4327ba28a3d7b3b4ab7985be543d31d735a29521c44dfb9f",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "d0f34ed2eaa74ed024b6a1965716427ce4b510b5b476ba0cf4a9f4ae5c9187d4",
    "sha256" + debug_suffix: "6f6217e00b35a3f446d4e09d876700c6c93033992ee710fc6ca96b6bfcf89e20",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "c1c48aa21c7d6d8eb1ce553b6cf9476022cd0c0e2954ad51bb8576c68044bb83",
    "sha256" + debug_suffix: "9bfa75aa87d128f3de8bdebaabe7451d4c62d959275c328894c815f7176f7ac0",
  ],
  "kernels_optimized": [
    "sha256": "2a4f3c401bc2051e23f239c493e92be6f9718bffbc5bd7f93bd6652883664af5",
    "sha256" + debug_suffix: "4ac2989a4a92b72e6d62cd06495794c7aca5c92e2a500491a8937e970fe883c1",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "ba7a0220e0b6ad8d9139b7cd9fed7d3deb8d9bc62a68f400ffb06bfbdd1d56d1",
    "sha256" + debug_suffix: "bffc4a43d304275125ae817505b2d8f245bfb975cf47ed1cc9f0833426904bcc",
  ],
  "kernels_torchao": [
    "sha256": "c1655bf3b34ab4cd5efa58104beb25fa4f3482a7d515b21f91a09eed71f1c4db",
    "sha256" + debug_suffix: "f99326beb42579c599b9377f86f79b97d801b004b2d138a1457fa5eaa032d973",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "0b8a963adf906824a960729cdaed31523724f204ad955e4f48a92ca70abe3e6f",
    "sha256" + debug_suffix: "f0ca78678ecf5492d5b8f7768d0d2a5562ec3ae6badd82ce706723f795a9c07c",
  ],
  "threadpool": [
    "sha256": "61da8bfca23c701f067f4725fcbfe606b08933a1e3629aa196db3320c886cf3c",
    "sha256" + debug_suffix: "42e154efc3bcd3b008027254c2bd5ef414273cb0222c14fd986d6e187ed7ca9d",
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
