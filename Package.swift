// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261223"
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
    "sha256": "23668455be9088c5ff684ecfc317d1ab7a8eb78cd9d7c925349a8fb4a1dcba6a",
    "sha256" + debug_suffix: "c07a0a0825822811d24c334dcf4c379e0bcd9239ed0fae2cbf6dbe75765debf3",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "702c195eef6869b2b8eb2fde743ac12893c997c69c0165a8f523a803e61e9e16",
    "sha256" + debug_suffix: "d590cbf00904b1c7f64f0cfb5b8c4082cbd0e55fe327cdf977be78adae1818cc",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "2b9ff250ffaf905ce0427a554659bcc32e5681e776acc19acef5e5881497a534",
    "sha256" + debug_suffix: "6dd6b96432eeef7b8c1f4a5c1ecd78343e3d498839cf7c7393280b6b96f6e033",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "5c22cc7b3980b7ffe9983fd3322ecba088f5f3b222f2e7b6222303613b78eee0",
    "sha256" + debug_suffix: "8cc7cb6fff6b872eef4bddd90eff92ddcc8ddc90955d11512b12bd24722f5805",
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
    "sha256": "951717b0a8466ea4b25e50f243e90c1249af00a97792113157be79bf627411f9",
    "sha256" + debug_suffix: "cf305b84ecd2b684a8f436a7aeb99e9a993643c187586b5870e276ef29238317",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "64ed6a96c980635d2c6aee4b3ee37cd5b071098527ee699369a0e390aa1f268f",
    "sha256" + debug_suffix: "2d14139bd47ef5216e75c2e729a8eff4f3ab3ffe20c36a39abff565586b0138d",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "71a395bd71743be25f2a802d9379f0c02a8f8589acb7c664ddb6995c454f7d8c",
    "sha256" + debug_suffix: "b7acab580b35122c30278e21e52cbcb8956390d03e6af71ad601726c4e9fd020",
  ],
  "kernels_optimized": [
    "sha256": "26e4db1664a25b9615b13fddae1eb638505171dfc1ab9bc5ab4867f168cd4cea",
    "sha256" + debug_suffix: "2552ba05e99dc0b39f6fa3791adb5db83aa6aa4b2c89fecd2c9a23e857d0f881",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "8a1840c80d0b3b1011bb22b69782431de701a00de79955bd5b1063a7dba933f2",
    "sha256" + debug_suffix: "15484d80b6b2a2808ec6167160c7439b15dfa47d11d5e426541f05dc0994c2c9",
  ],
  "kernels_torchao": [
    "sha256": "0a9afc63897e7d98f07f73047e15d3763771098581eeecc22f87b7db06724090",
    "sha256" + debug_suffix: "9efbdd6fb7a6ba0dfb94b8deeae3869a4acddffb8d91232a818bd062cf6452c3",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "96e9d645894ab493fc971cccedc64b695a5f66812d07027cac8eafa1a575f19b",
    "sha256" + debug_suffix: "dd742f048a7fef1aa38ffb0c6d4094ddd3a47a9b89ca5ab2fa290833684ed14f",
  ],
  "threadpool": [
    "sha256": "124fc65859902726d5cb2edf91af4167cf5fb0ed85253f55f9bc3873bedac6b3",
    "sha256" + debug_suffix: "2b24fb6048f16764ebd8b237368bd9f3dd388eb4f48705201708c665fbb2b87f",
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
