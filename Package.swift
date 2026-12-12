// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261212"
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
    "sha256": "9a39904a9ccf06a91dc6d88c42eb846acf4ed719cdb45599a4fa4e78164f9525",
    "sha256" + debug_suffix: "07cdfc4fd5c4cc18ec214b68df170bc6d6b0c51773388b825f650bcef91b76f6",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "0e45f3c0819bb9bb5722b2b998b89d0db13808be5b1d39bbaec5bde20dc33836",
    "sha256" + debug_suffix: "2e85c074ede0f96121aa8f557937033b0c68427abd8bbb01d98f0e442b1abe1e",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "a524b289aea2f59e5d208e60b417d9ac27f6c74dc6ac0879bf10f1d15d8a1929",
    "sha256" + debug_suffix: "b7396caa46011f96cd05f12a4f227d7f216c13b5deeecee95a20623a26d5864c",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "8a1384bba8205575114e21a4be9393ecc7d852e0be3620ed82bbfbae4cfb8cb0",
    "sha256" + debug_suffix: "13a7964352d38f2c601ffd20970f51b8367e44a4821e637b8e6b9a02e009ab78",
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
    "sha256": "d8de951a541b277d6c2717c7ff87ea3844a9a8fffcb3f2f2be277ab6a6516ea9",
    "sha256" + debug_suffix: "7141a88f8ec9cfdb84c208a99432868141e3c057102b0c87a8b2ab33286c62dd",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "e69f3513a5b7707d299f949e32fcb6d4824eeb72a14574626ccdca772200b965",
    "sha256" + debug_suffix: "2b33dee56e88319c712591b23570f33e197d7a1314a407e1623440cc3842476e",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "521b8b8adf4785f4f452571dda737cd3c6177b3ac1a1ab8a14ce3dad01db02b5",
    "sha256" + debug_suffix: "212b2f310187edb0b3c8f122735596678c50bba9eb0215077825a4ddef2cfa75",
  ],
  "kernels_optimized": [
    "sha256": "54b1b350a85b8853427278d97d398ebf5c72e6c92593b636a90a729b2fa666e7",
    "sha256" + debug_suffix: "7be11f64285ecb4bcf72f9f65333c78956f9ddbcd7382e94e0cc7cad96fe83bf",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "04ef0ca732c2d04c96829f61dd7b927be6ca201badb0f65eed170415f109a012",
    "sha256" + debug_suffix: "3b32b39b419fc5da2603ae0822656c0cb05c672a1ae76c18223c6046128c766b",
  ],
  "kernels_torchao": [
    "sha256": "4a086efa5592d883f63fe4e9d1837956752e0705245ecf44463f2ae296e36c18",
    "sha256" + debug_suffix: "6034169d990641d5e50098ec5dd440b8dc875e36c1179c3dfe4edd3594e777c9",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "92c14dce9e5348f5955ffb6ddb5ee8460da01c4793fce9e769722c94286c04f3",
    "sha256" + debug_suffix: "c384862c120dcbd9203ec4eac8f460e9c9af637c338a60f66ea79fbcec41087f",
  ],
  "threadpool": [
    "sha256": "08934a238fe11b26bb79be124869fd29d9f4fd56701dd26730d7ea0789707767",
    "sha256" + debug_suffix: "19f8b584016bbb3899baa02ab8c590b0c5ac815560e6ce8019bd7c2b6c59ab9c",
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
