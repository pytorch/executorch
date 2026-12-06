// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261206"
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
    "sha256": "ae11aa1c47dd9cc0e1426f50dc5f8d4506717d90b4ed4d9cd7d5a592b31bc038",
    "sha256" + debug_suffix: "2d4f01c0484c4a1abcc1e4e504904b08b5ffeb1ae66887573a3175437cb513d4",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "7bee5756f9477649f8c18ea7d8b74620cdfc86a773037296c80fb92f8ba6ea22",
    "sha256" + debug_suffix: "79ba3d3a4c324d5eea1a53ab2342893a78b3bcfb4865a9cf02dae5a72ac12024",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "a3776a0b251ebd410b2933207088149ddee2053241f3ef5e0e2cbd16afcd830e",
    "sha256" + debug_suffix: "ac6fa2cb18983dab3c2a8aa36f6e8410482f2918848a75524353533d459c3879",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "0519a7719ec262fa1f397af65c1fc8bb05324abdbd0cd8343179b16fb91c8d12",
    "sha256" + debug_suffix: "23632cb7e24564e960ec933ac98c79491013d0c28d41249ce41bddde616babf1",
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
    "sha256": "ebd0f5dbc37e3971fd1755fbe69b9b625276389484641b7ede1d80649d91bb3e",
    "sha256" + debug_suffix: "5a84c508d57cf14d5d7ba8eb4f49df207858d1abb4f2ba57b3a33467faf5d155",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "6d7a97564d527d4ddc2d6a114358ee5d1b6f158bf0aef90dd16b2195af875988",
    "sha256" + debug_suffix: "2ab7773ab73f4f8c9af7c1555840fd77fbc748aebf4c947ff8820c84ff55deb7",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "a6582e9a11ac05a2e7b47877d86daf6417316eac2b4eec2d282175ebda91fcfd",
    "sha256" + debug_suffix: "84bf0a79bd12c7e228d5d6dc29a15b9b28c60e3b863cf12fdc83e2176fbf5d49",
  ],
  "kernels_optimized": [
    "sha256": "f83ac209e353f5346afb2663ccbbca1554dd1836f5c7e9cb911231aac6643f7f",
    "sha256" + debug_suffix: "b4f6d0e2bb6056aca2fc3e4069ee7aedf1450e3d104b8a60837b97f64935b1e3",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "2683e615a274985daa6fd8236ea103fc487241957de49ca444db371e2e843241",
    "sha256" + debug_suffix: "42a98cee31d853e2edcdd7c65492d57bee13ff85c3914b5c59a4b1d62bfbd520",
  ],
  "kernels_torchao": [
    "sha256": "d6b4107f5257835100b1f26dd8c669c1bec5e0126b345079f9bd92f44b4384fd",
    "sha256" + debug_suffix: "58f550ea7348e5b93d08700e0c57d25a92c99fbf8c8ff0de4babda527744c3cf",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "eec6c002c5cb726c74fa081dbe3d4628db8c806b50779840a94bcd8a7f584f73",
    "sha256" + debug_suffix: "f5bb0e2bac78e2d504eb23bf64c6e0ba62ef20b8bc48be93ba587ce2a358e1c8",
  ],
  "threadpool": [
    "sha256": "33c807a45237b49e4ddcfa7eef834f4536cb47800d25fec30f62dfb808be9330",
    "sha256" + debug_suffix: "228bd3356868e3d94ebf74aca88a582d6bb3d28b7b9de71bb44ae3041c10ceb2",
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
