// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261129"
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
    "sha256": "53b73ffa3b3377672253180e90684f699fe6ef4e2c0ed6e4b8ac9c9a65202c2a",
    "sha256" + debug_suffix: "12dfcb6e95e723af2c6809134b4ff51e46121a64856e1be5a4a0e64296629965",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "588049e8422614c2a5b723eaa4aba873b073905d922f32f6bda1790e40508c30",
    "sha256" + debug_suffix: "45ff7c604e6c1b0d5cc56b14f779c9b877ed3e979bd70282494fe0635180367e",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "fad710e3612ec91ec42fd249261224e8e8ae9484297ecb553be7303ce05a9567",
    "sha256" + debug_suffix: "ab721e9d1383f045aae55448c8966a8157b3f83229ce2113a61fca94279a5c68",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "a7cd52c655bb4962e4f70bb3798fad8be994dfe4966917a72d32d4dac2a6a46a",
    "sha256" + debug_suffix: "6f887fd29d0c9d7284026787c0b3702cef8a957c5a8683a1c6c660c6057d8290",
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
    "sha256": "7c0d1a6a72f9242872bd0f54767e116227418f27330158259a1886115cc58989",
    "sha256" + debug_suffix: "92cf47869cb7ad4bc752bb3bb6d20523937f8428cfab9e22b221b6f376d6d3c2",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "9e14dfdd7513b97d707e76d149c8eea0742b72a390a0a13d1dd2471047a47440",
    "sha256" + debug_suffix: "930f0d67ab25900c0f80545f3bd39ad5291cd0ed0ba78c723b9543cf97a5b818",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "adc490b99f950839d6d125310ed4a18dd0585f2d5074a920749d8a2502021422",
    "sha256" + debug_suffix: "244ad55a42c2c09010f0e567cd97560d029faddb1bfc42067d15ee8f760b4bdc",
  ],
  "kernels_optimized": [
    "sha256": "2ce2036b33728d310a6190651a060e32cff94423db2b22f4560cb135b0ac51f0",
    "sha256" + debug_suffix: "cb78fd6f3ac55890f1c001cb1a0742f3f04006c70c099af0574e5e79a8ab21be",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "c93a300657dce594ad91439d4888f5e63ef34c66f3fb4788f8f257eec52f43b9",
    "sha256" + debug_suffix: "99c12182d267f00b96f010b7fee7451f437a47ad8483892ec73374b03402d1a2",
  ],
  "kernels_torchao": [
    "sha256": "62d95f3cc0ae6286c1984beb01e7aa74249445762e716a1a0ac7ef6adf67a161",
    "sha256" + debug_suffix: "0aa32eb1e363fcf1ed415405d632db591c541d25fd91c95556519649cc5dda2f",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "675b5525777674cd6e1560d055e2b026b3421a15065169e8b1ddf4a453d300ba",
    "sha256" + debug_suffix: "4bfb95f3a443a443c59889ad747bddb482c591db68e75be404adb86f006fc973",
  ],
  "threadpool": [
    "sha256": "15ee229c63f45cad22fc8b79c3cba49b921e3deba99d6ff2cb1d05ddb5cbfae6",
    "sha256" + debug_suffix: "f128f67ca7852327c835d72e2b8646c03ad35d06369c72de1735b7047b6f0cd3",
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
