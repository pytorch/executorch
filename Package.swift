// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261221"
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
    "sha256": "2aaa0fb028f214f36fc5f35e0ddf0cbbb391553eef80d5e6469ede5d57c863ea",
    "sha256" + debug_suffix: "68a4601b3ccd051c205f91602a625538824a55e2e61ee582b103deeef8334a08",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "adb3196bb2e15c368c7c0cf4e963b79f710eb3fc181e7a377eac34050ec0e735",
    "sha256" + debug_suffix: "13bcef19a4ba3d98e51670e67154b854ee189c52c1acc007333dad8b1ce8d6e5",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "3bc55e5250836860b41c203b1bd48ab34b12437b7d769a19d2d93727832fe224",
    "sha256" + debug_suffix: "3fe330ecafab4125835b04816a1b0bc681acdffb6ea64ae359ab3d6d0039ef7b",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "9d0e0276c02a5b1aa15f32bfaefaef9917e24029b004b4dcbbf8f4e508375c1f",
    "sha256" + debug_suffix: "8c14efba6bb8e6da7cad14b13839a4d44e73d204882923a34250d3482a6192b5",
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
    "sha256": "b3f1e1a8f8f8bfea6187b689d2cec3f4be2f4b3cce3d952b1edc3f5ecdab956e",
    "sha256" + debug_suffix: "b8ef03ebeda89041eb45f74b7cf7a8d3b5f4ad1b82985c798c51d7293ccc8c5c",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "38c724f5682610f576b9b7269c61aefa8847b3120bb4a3d11dee3e4a8c4e02b7",
    "sha256" + debug_suffix: "0faac412330e01ab128fe793639b06dfc0943f2a8105538c0d9880a4b3784fb4",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "220643c0f4d53a60f49ede3d02b1484c4f7e3933c0e1b961a9ba490ff43d92b8",
    "sha256" + debug_suffix: "5722d37847a61092b8a871301a154a8d7b8291bf0a58c6799a530c3c6215c8e2",
  ],
  "kernels_optimized": [
    "sha256": "52f816ac78ae7191166b2f10a980fc8a5d7dd137a737627ce81d9617ef7b0fb1",
    "sha256" + debug_suffix: "cf8f563287e8438827c1db7c3c1a82de97f1cfc9ed4e501f5c8e7684b8fc59a4",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "4b2c2805f88015946b92a87daf64dd1d8b6685b00069fa91e76ad2e188846e13",
    "sha256" + debug_suffix: "73d4cfafe696bec9423543cf409759daac26e38e803d881fa31962a94babfe3a",
  ],
  "kernels_torchao": [
    "sha256": "f992e9c0f625fb76e7904bf7dd755bb566854046374e82ea96d39dc07bb583f5",
    "sha256" + debug_suffix: "7b30c5b2ff69b9255443348701ecb025cdce4dd1e479a585898458b55c765cb9",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "0fd7c78b317ccc3fee43f4afcaac7aa5fbb793abd9a7965cae30951344dd652a",
    "sha256" + debug_suffix: "0c3ee5fd66f9b7b88e531e60349e8d45b9fc5fa0e16dc21d010f48f9ecb2913c",
  ],
  "threadpool": [
    "sha256": "25205028c2980d064f232a12f5a8b6cd8a7ffad5c7a042ed1dbbe272f2dc0fb5",
    "sha256" + debug_suffix: "aa8ccd802f35ce81277aafbdbaae0426c39cc014746c64b62167fd385af72c92",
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
