// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261227"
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
    "sha256": "cf14b6bdd725325136a80f672107584431037510e67c1d5a6ca62652d8ba35b0",
    "sha256" + debug_suffix: "b51b2a9e8ee5b86018608151261a5ba37330dcda458758036992a03eebd1c65f",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "9f85802ebc3c0ec92c48443c44ab5fff44252b0bc99e5c0a156d1db1ad27077a",
    "sha256" + debug_suffix: "2c21e204d6aec0e04584137300e1adf793f86c5e05a1e0f35dec8defc5ffdc98",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "b1a526c359fee9d524a5a018c139c9611040b8a0b3e16ec63d733b6d7f2e8c87",
    "sha256" + debug_suffix: "de8675e258575b6b01020d501a4d6bb537d34a5d286670e0ff422bcf5618aba2",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "5599460ed83ce02bd1b9b7b5401399d61a02f6ba38c4edad94b56fbb08484a3b",
    "sha256" + debug_suffix: "fbb08de24e359ed40eabe5fba627ecacf9484d919a684c92d82376946ecdb537",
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
    "sha256": "aeb63794f981497ede10e1fa488f912fb8aac226ddf25871ca1df9747fb8cec8",
    "sha256" + debug_suffix: "9358cb82888a859cc0bc202a373e4657d0657fe10b9399bfc0ec14be1514907c",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "3398bbfa0e96bcf46c80ad98bd1af3a2b44fedcb25361e0072d5270f9fe6853f",
    "sha256" + debug_suffix: "af5e3e08f73a3823ba085650670d0aac917d07247ab6ce65bc2d2b737c6990de",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "5cbc860308c5e9d2f6ef8cf133eeafecab6ea8c48ac3314a8357dca8a0808919",
    "sha256" + debug_suffix: "bf2523a4bdd1972f7317fb549c960690716cad5ab7cf6f8ee6dda638258740f4",
  ],
  "kernels_optimized": [
    "sha256": "284949117e14bfa099bcb1d0e5afc9745c9f94cae6fa085b7639a1fcc80815d9",
    "sha256" + debug_suffix: "35edd6e51f777afbbe8f34d55fb220da00d1935a14140a18484fc5c6c3f26a9f",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "302d50337c7a2a728c326380a742142b158d1c5a47b78ea471cd9ebdf3333b46",
    "sha256" + debug_suffix: "405fe0bbd4e83651221489b5bda971670dde38d492c58b46710c153d5dbffa23",
  ],
  "kernels_torchao": [
    "sha256": "40f777cab39d9644df7b0806a1a0f2177f4521d7666413aa7ae4815f7404744b",
    "sha256" + debug_suffix: "af745c46f8c8cc48c7046578ebdab059682d756d09c6880ab9ab7997bb7de4e2",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "a22cc41fbf1f6a1057faed6dac2f80c0261de23e0b8254957ac030d698155ab0",
    "sha256" + debug_suffix: "358b2a199f2fadae001bef2c3a906d4ada43ca0b3797d5abbf16193dc2376378",
  ],
  "threadpool": [
    "sha256": "e2967f8fbcd0731d40868d76d89ed2cf55fb0edc31f83afb5699325c401348b2",
    "sha256" + debug_suffix: "39dfa3592e0b070ddcd5ec2f457872a6523bbe3284588f0e8590446e51d6e242",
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
