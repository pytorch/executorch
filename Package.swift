// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261130"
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
    "sha256": "3bdd9cb09ba9f2be9a90fdac256bb00713246d42413e904ef498b3f1b1f5b145",
    "sha256" + debug_suffix: "1efee255faddd60eac16a1bf4c7c808a8502441f62f91255ceb2e8ce7821f918",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "4ffdca24ff927023fc5cf3e90ed09811dabaea63489014ecc901aa8d8bd2f4e8",
    "sha256" + debug_suffix: "8dc0692607072d765f1ef9462a83e8c1be2139a29d09044e2bda9e58066232eb",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "95dcab6d23132bcec655cf00ca7525d496c999119ed178105ac9182f179ccf84",
    "sha256" + debug_suffix: "be80a14a8d82898c1e7481b5fe212a2104d317c611efadb5547e952a3ff75d2b",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "491ab96e206e5642c389b2e6fbeeee5d830a21f109e2071c694683daf47ae1f4",
    "sha256" + debug_suffix: "eee47f3ca8d94ae20817713122917fbb67e6bbb003a2ab363046b1e1e4e4ac47",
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
    "sha256": "f5b814ef7e61b83269bad375b2d1adffffa74da7141c01dca304ff6aebd01af6",
    "sha256" + debug_suffix: "a4e2b5eba4f3e4b1454723e66b6d6fffc30345b8b4b287de903dee73cc47cf9e",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "18bdd3838f5275d96d426c8dbbb46054c55de65d8e966c170144efd5666ba4ef",
    "sha256" + debug_suffix: "c8f7a2cb71ca7dfeb0d0086ce6f3b70858dd9b96d309c668ec1696e4f69f038e",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "b1eec8a22adbd159fd941a68dc98caeee83773b768bc269c190e3b1e3225a542",
    "sha256" + debug_suffix: "37a83e115ec43768542c349d607568972f2e8dc148e8cb47e15b2ed9e821a364",
  ],
  "kernels_optimized": [
    "sha256": "d22765edc3b26a4ad9df709818b3bc04e6ee049bcf63f00d2e9bcaedd05008cb",
    "sha256" + debug_suffix: "d89acf0b222197189964825ce82d1305c0ff4f5744e1f863f77e3ca1555c585b",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "0c770205cff72453804a9378c65c2f7f5db2c58b27e598649169635486d93507",
    "sha256" + debug_suffix: "cfc8058fb2ae2a9f3af50d3656a3ec1f8d2e345bf40554f1529893405f0f75cd",
  ],
  "kernels_torchao": [
    "sha256": "3ba3d4ed0d3e537c8e1766b256f436b2bb4d831f16f1b0d6860b36b26c3b1655",
    "sha256" + debug_suffix: "59621816cc58b1023671d1c387f66200e6de2650708e90ab2be1b5e2a083482f",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "d4f3bea68c0f35aab2b99ae91fff502f4f2206f6a74a4032dffb71b8fb625221",
    "sha256" + debug_suffix: "b5c3e5625ef0714742f5947a831b8a43998c7af3a74228e6bf7c6e25916bb3b6",
  ],
  "threadpool": [
    "sha256": "ff1923195f8e877e9567f29612b8533bc1aae7f926e2eee9dc98a2fafdc1a67f",
    "sha256" + debug_suffix: "672eeca177d3458269eaaa978acad600a91656940746012f4996578f7fb2b8fa",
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
