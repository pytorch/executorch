// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261220"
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
    "sha256": "61984b7dfff1eb98c7fb10d5ec02b50e07c0398ec5a83a313656638e1deca591",
    "sha256" + debug_suffix: "91353e63f361a3e3a5dde68877872329181a07aec5e246cf499085ec23f626bf",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "7b4365d50e5ce30c1d4be7dee892cffa6dca282e59bcb6328bf01ba13dccb2d8",
    "sha256" + debug_suffix: "dafc58388a386475ae382d12f90a39266cc6e66b9cdb29b3ae25a0522d1b2499",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "e1af3fd1d5ec3994fd29bc2447a13d5cd7beb1bfae8f510388ba5c5fbf7979f5",
    "sha256" + debug_suffix: "2b34c5332749ec143e69476e59cd3fc33a31c7d2e521ad9e3e8bf815054523d9",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "53f8ffd4c6f44aea16fe4e50854957d114534de55df774e433828035c88b11a7",
    "sha256" + debug_suffix: "b4301e082a442b5289c533faab0a62d43433db74e5317916a5b63b312738982a",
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
    "sha256": "c80c5b494b84d6a23340edafc73d1a3d0911d3d532d2c0d30a183a3bf244e4a7",
    "sha256" + debug_suffix: "5f37e92f616927f42b45526abbbe9deacf6f1bf009ba6e45da59159d30291c97",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "319231f9a481004754e888312bd9f0f578820e3ed6ed5e935be58f8423a11a28",
    "sha256" + debug_suffix: "92699b254dce3852fe39491f40664a24603365ac17f9d9b1f571aa48196c53ae",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "4d7b5af37d25cd8f62a3aa071e58d1eb67096ead135091b4a85d0207e986fae5",
    "sha256" + debug_suffix: "90bdb93b514e3bd1f4046e1959d60378ab03132d6851a7f34edffcc16c546801",
  ],
  "kernels_optimized": [
    "sha256": "23fadacd47ac3bf5efbffd1f2dd56146e2a5439c8584a78c88f5cfe7201c6a90",
    "sha256" + debug_suffix: "f9ddda1043fa7d082f9890edee7c714145e0df2de31ddcbc232d7bdb9c7b994d",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "06799e2c16beb01d789c4d7fac7878eb9b644ff8e2fd44b5d75cd92802c4f651",
    "sha256" + debug_suffix: "cf8dea61471650791fbb98b6be3fa28d84fe9518ed532142122edbc94fba39cb",
  ],
  "kernels_torchao": [
    "sha256": "ee1a9439823aea127202b00005c760cf047c11e776cc6bc4202ef3a4ab4d3044",
    "sha256" + debug_suffix: "7d3b326f84da8dabb3de01747bbcc8e0a8d303ee80b51d905daaca776d277507",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "2d866383f54cca31f1da3b69b92a044429d2158545e4286757cce4daa1e0ea95",
    "sha256" + debug_suffix: "2f2f8571b372405bb5cc09d5911a6e750c537829a3227a8111f2f9aea4937a48",
  ],
  "threadpool": [
    "sha256": "6e07bb5844624eff4176c3144db4fb9c501570f2313b60bc7f660bfc5716d6cb",
    "sha256" + debug_suffix: "483ce13a7904c74f811a7a1865cb497ce41154a131b851d174a780ea6951f760",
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
