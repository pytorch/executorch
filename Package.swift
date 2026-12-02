// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261202"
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
    "sha256": "0dbe56f031edb61f60f992cc313b7d8936f234c8d41671bf15b88be4c73e25a4",
    "sha256" + debug_suffix: "d66b712fae7a019fba53a6f2b904e8b1476167f18e8abbed493e7f6324c7b844",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "76612522229d6d7fa5a159d511290b76c1d9b90d83ae9a46112ecc7644ade825",
    "sha256" + debug_suffix: "f7776b05b8f61a787ed73312c444bdd822258c163fd47c48b8dad087e36e692c",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "48fdd623a29542e11d0f17e045404df7c9dd04aa9647ab5ef56291647610ed85",
    "sha256" + debug_suffix: "74bf0f7517fcf7186d038eff0016562e356fde1dd5668437d6348c1886de28bb",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "32de29cf42d6be3f14cc74841d1310ec72408b5e43ef667580c2929dcd70a651",
    "sha256" + debug_suffix: "5d65c3f6d514262bfb359c1d4cebfc3b34814af8d1c151cd04a9272105fc43a1",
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
    "sha256": "94f34b972b1690cdc39dff09d82ba71b66dabc64f0030206be4907cab63de78b",
    "sha256" + debug_suffix: "c92ab8b409d6cd8517a1dff2411941916cbdbc48e8a3293519cd5b486c6dc580",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "0fc901a08b972c3da692ae24770a21802510b57dc566bb59fc337455c8afe5e1",
    "sha256" + debug_suffix: "2b552cf255dabdd9ecfe66f3e1f5042b24efe2d97f23f983b4830e0358efe125",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "ec6f047655ada127f1b9bc33b7b44929b16eadb33fe1d71b9d7a69d83f3a1005",
    "sha256" + debug_suffix: "2353d7031117f5ba7eb8b3aecf83435bfb81f043741dd96f611b24556809733e",
  ],
  "kernels_optimized": [
    "sha256": "d5f56ee90e27a860c4ecf2392832eb236aa8e4371fd644cc744b321ba0b2c121",
    "sha256" + debug_suffix: "0aa37600bb0ff8de30f44b77082ebc0bf78e9506877fbf519ec415a0751ccc42",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "69323e88928cbdffac9063597243d80d0fa338ba33c0fe5a0a42b2926bb30e92",
    "sha256" + debug_suffix: "c69ee51cfd4d50e14bde8ab6f11af7b7ae8f43d29a190b853899abdf4a43bc38",
  ],
  "kernels_torchao": [
    "sha256": "5ad35e6e312e8e1b1082df5ea3c94674f30e35463af19ad89d5989ee8ec21fe6",
    "sha256" + debug_suffix: "4a23c5189828255d0fa5655cbfaeefef302014e373af42934136e7e52b3a5155",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "0043cea3ac7df6a7b8f83d78cdf64c4c0e08b28a3c248a4b62bb1a574473e906",
    "sha256" + debug_suffix: "d04bcb3358694ec1726f0fadad6a7202de3be8100eb2bcf6877c38e97b8d3349",
  ],
  "threadpool": [
    "sha256": "889723e6fcb86b96bcd7d5661e3be097e9ac39e6659547e8b035e54eced1f6d6",
    "sha256" + debug_suffix: "c28772eb7dd07c2be07b4bfc6ea933680c577e8a2ac0d8d058acf2af70d30c8f",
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
