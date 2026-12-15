// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261215"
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
    "sha256": "6a6aa85763bcffbb553f0ca35cb4fd01732a75b8cb3b7119ae8aa85657e5f573",
    "sha256" + debug_suffix: "ef419900945ec3af3a75275a9e0555333d288750777b0062b1ba272d26db9628",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "7815bd3b15ebe782ef9dad4ab281d48e3155ff43789ae3c37b488e56bcdc321e",
    "sha256" + debug_suffix: "e5cd8e5895a464ca9c4290e3258ac7994ecd1c72db936424847ebd18f31226dd",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "2f8c560a63ea1fe936c39a67e8a7485adea6059c6158ceab38190828646b672b",
    "sha256" + debug_suffix: "8694b283b19bf5d9675893ceba5cab2179b2cfb89cd327a721fe64146d2f1431",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "ebc3bb4bc8de98570c34054995cbb2cc81687ac3f2a4c1cde08c4d72c3e975da",
    "sha256" + debug_suffix: "900822b874478370fa82526bbe28091d550f97cae3e41f89f7ca6829b6270f73",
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
    "sha256": "dd08752a1ecb01901e99a5d32dc21e0ef1f19448fe64b7b76a560b17682ba1fc",
    "sha256" + debug_suffix: "89416134b0164acecf6b7fa9fa48ac992436e8ddb1ff72f1e3d66d7337c96fa9",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "5030dbef88d271b66089ef4adf7b09250f2b3b0530d7315953c1aa5ca508f8bd",
    "sha256" + debug_suffix: "f8674f41beca1a8113b874bccfbf497803635fb8180c6fe8c69eb20df39d1295",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "ed4bb8ac8d88af3ea8e555b4143bfd3cda57dda42c324bc09a2fba46e4db8edf",
    "sha256" + debug_suffix: "c51b6e93f40cefc6173ddc3e934f065fecad56dde2cd94388a853930b7ea7146",
  ],
  "kernels_optimized": [
    "sha256": "ac045aca0d3852ffde15743127407b53eab0ca1d7d9c83c3ba906be131591507",
    "sha256" + debug_suffix: "53ea1794e682e94e2dd44354967cb35a8503cee4d5db78301fc728736e5d6dc3",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "8824b280812b951667de6fec749a9b8df45ab65e481363273c202bb07e9308e3",
    "sha256" + debug_suffix: "0d009f7b0106113ea00e7be1e3ed0cbce783eecbf038d88af606b6182b82ecbf",
  ],
  "kernels_torchao": [
    "sha256": "9e36fe6884d1be083afeba878ad7b9f58634512c01f8e4bf9a6963bb1cb0abcc",
    "sha256" + debug_suffix: "8b8f6199ce365caacd1e01bc768701370cb3bef2d70ad0397337e5568dad90ec",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "76ad20a8c2c3cf734013cc3b99adec34fefbcb2be9f794a907d9ab33b3b03ca8",
    "sha256" + debug_suffix: "ed3542e0154be4d6e1d117f6e32a8c2059f2275df403235f1758a0c72fd7ed60",
  ],
  "threadpool": [
    "sha256": "371173aa17061e3c79a5e429bdd84cfda41fe781e2b2955cf91b38f3ea14aae0",
    "sha256" + debug_suffix: "3638c834486197a06856e13bd7a4337a51a5063ec75d8bacecc7eeec465d03df",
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
