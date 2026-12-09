// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261209"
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
    "sha256": "507cf17c536dd4e1f083d85331391fd6675c6562846eb026df132f67784f855f",
    "sha256" + debug_suffix: "e26c09ae80b11b869bfc1fc24f98e5dd39599244c206896809e2cd3602ff86a7",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "460b23f426f4679dac34b754158c3bda9e95c240683c87baea4b46509d075f2d",
    "sha256" + debug_suffix: "ca117e5bb325185af07404eb7a587d70b07b5d9f70637aa8fb983d14b12bf151",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "84ed69ec0a609a0e3b097ed2e4a35050c257214001910f84f7681170347423e1",
    "sha256" + debug_suffix: "05bc34781c599e34b4afc1619b09b0ddfdb0084cacbc2a771ac9c6e7f7315945",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "2912708450ccecfbbf4bb824e72517b4b27a019105694fe2591f3d84a6401a2f",
    "sha256" + debug_suffix: "ade8bbde50bfb8cdb2e73b4ae21d4194dd474118ca4a44017e7946081cd5a672",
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
    "sha256": "5e954887ec239f53a033de60d61ff0ff49f3bf4a4e40a9ed9f03a06863aabe29",
    "sha256" + debug_suffix: "38c680d060b0c62fd989fa3320ca08dc5d8fd2a3226f73f0c24d37c3ee805f3c",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "2c1d1da7f4c6656c6fde4c8de18d915566a243f8344089c29023023a49201a03",
    "sha256" + debug_suffix: "d0ff205a296b6f094e599cb7f3ce922b92f583f476b0f0dedc4d04f400b41173",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "ff69f9dac2261df276a8339e5eedee8a8023efd2c4f37abd7149d2dfb871d916",
    "sha256" + debug_suffix: "3d87e5dc4a8c38f799b98af71ddac8f714f554ad209c70caba4f82ab6ddc6a27",
  ],
  "kernels_optimized": [
    "sha256": "1c0a756f16f4e6f3023a9967f6a11364b6d13fc4491af21765e65213c70e539e",
    "sha256" + debug_suffix: "427b306084bbb2669d916019d0e12c4890b111062cb7926f3422cff810e53451",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "28d4a3a83b1af53f41818b06f764dc9f9d40def3af4b39dca9ebfbb4731a6bb2",
    "sha256" + debug_suffix: "63f21b7006da1eeabd75f87f2461b14e6c780f73b35dd75fcbb74b2119eb3f5b",
  ],
  "kernels_torchao": [
    "sha256": "b8483ff4cec0d3e36fe7666f5e7ac925178daf8f24dae940e695c2c11000166a",
    "sha256" + debug_suffix: "b195757e986c7b9bea26b3e506454a0de444bfa8ccaa1a1adc1e5b4776959a94",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "b523be9ddbbd8fe20814eda9f407098bfcee69d3e4633584c08f91bc49177216",
    "sha256" + debug_suffix: "0ac005ec85d17f0f1467316bdd82d8230f29d756269bfb1f768a3c58cd3757cf",
  ],
  "threadpool": [
    "sha256": "35db7cc12925ad3f5257c1ed0b55e1cf8b44f21e983aaa4ab64416549911ab48",
    "sha256" + debug_suffix: "9c032903a3445b8ccfc9da4f78c4121c742617b6042514dbdbeb2c2a163af52f",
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
