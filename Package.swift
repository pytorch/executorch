// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261208"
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
    "sha256": "b0a13c1ddc5437a499944a9816ae5101da55287d8b6e6f3d4bf321661c374727",
    "sha256" + debug_suffix: "77bd841447097f37ceb563f2164d04b1eba2a2d3c9f6215e06feeed23ea232c8",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "e40d4c68e059e2af51c8492dd798abf993b927704be5107535e2ec4ec1971fe7",
    "sha256" + debug_suffix: "a11a6745af632de0f35d145280924da3e5d5cb508cf659e42e11b36be4be8702",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "c344ebf1d59d96cc03795a7621b52fb396b37ed317d2ae31d66fb7a64e351471",
    "sha256" + debug_suffix: "bc63ed38ee16c7982047ec827b1eee9c1bc24de97f971d54c716437bd57d1554",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "d0414dcc2e415b22d7f02084f72469f6ef6eefa0dc1023b540d3a99ad5bf4c5e",
    "sha256" + debug_suffix: "241fc7554d0051c67bf54abe38e137621725f2e21f145a2a8cfa2b85060ba4e7",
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
    "sha256": "38c34f196e1a43ee997055e68a468bf819212794ca25266518dbce7f61f9d4be",
    "sha256" + debug_suffix: "7b64d6afe8152f51ae2f959af7b35a25a71b11f0b7749900cce2cce12e26c51e",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "9d5e7117002b83fd7038944753e16768af18c779a11d533e638fa77ebb6f031b",
    "sha256" + debug_suffix: "fa27791ce8c0a58cf954e061e92bea4df2e74739ab63f24230856513eebe42b8",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "b2018d524128911719a1b9947cfacd1bf31022f39ff45e5925eea1f11d63d139",
    "sha256" + debug_suffix: "e51ad8b45d495aff1421255210815e16152ff23faddf09d6da50fcf3b2fa92db",
  ],
  "kernels_optimized": [
    "sha256": "16a6eee40507d6c444ca6309e7229a1599767cdadc56b9cd5a4955ed771bf785",
    "sha256" + debug_suffix: "5aa53c91aa0debf63720c302c6b762ef0f98f2c6fa798dbb670e2f46527e3e03",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "4d1890efeaf1645e1fe262edd09facb031d73936fea804d5dcf390f2392c329e",
    "sha256" + debug_suffix: "afb25ca68ed9f8e8d0aa7f173b884517373e8530c97f79906d86bcbd7096d44c",
  ],
  "kernels_torchao": [
    "sha256": "baaffa83fb80c5e6b248b7161c072ed5e95fd0ac6f92dddd954e66b86b3cb4a7",
    "sha256" + debug_suffix: "6f5d8de353c5e7ec3c08e39ed2b161cc49e5d0424616d35becfde3076db5036d",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "a63c71ee9a04a0278a906bbf4b12b7c10b845f884530a7426472e796afdb92dd",
    "sha256" + debug_suffix: "5fa609d8fd13a2ab96b5b80f2d96f18274e5848572b9aaced4d1b4cc4a996078",
  ],
  "threadpool": [
    "sha256": "23bc6ea33c2ec29f992bffedad79fd85195937c33ae57e4b6101e0db918cece9",
    "sha256" + debug_suffix: "6a40a366282a9c04de4c932603d5bc943c0a606869cc24ac48d830be029c06ed",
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
