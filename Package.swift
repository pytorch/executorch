// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.7.0"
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
    "sha256": "46da9fc6b366c8e159ae65eaa5d18be800a05f97189cb9bf1112db1c92fc44da",
    "sha256" + debug_suffix: "e55a68d9fc1abca2ecb5beb97f777b57c2b3352fe08e00d481e70c0691843266",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "49024036c7d39a700b55d4dea85a4f8143d8bd77b29e95d47ca5a49a6ad66bae",
    "sha256" + debug_suffix: "298a26ab6077363e49a04f8765ebe8271d53a89e036beb761d57eb602e1ecdc9",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "b7fe43589a8f3de7dd1503b766531628461bc31beaed1cf49c4cd9472aab667d",
    "sha256" + debug_suffix: "9c28ac68f0aa9711a9f8ca83126d009bb5100840024d510e9f318000cdffba8d",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "0b4f4d0f5f5a14e43b592c43aed7c864305fbbf68abd1c7fc53139a867a46d28",
    "sha256" + debug_suffix: "16c36ee3ca7e8142929cc8d8004f8fcc836277b3b25fbbe6f261114c3bff80d6",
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
    "sha256": "903f3223b194b457857a447165ec28b918991f6d1bef46711c31b17bc3e85e27",
    "sha256" + debug_suffix: "71efab05ca9fc1cf6ef0221a1b44000b045c5df79e6f36d36dd72254efe6e8ba",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "33a4f5ccdaddf5a242955a33522c05ad7f01179afc0076dd3ce3fde6902210fe",
    "sha256" + debug_suffix: "092792163a2456c21a44e0d4c379d5c336a0335f99dcf301364ae69b22682f15",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "e2290476d4e5321ecbda9ea3b97b813bcb7341fc65afb1d7d115ec15245f2d89",
    "sha256" + debug_suffix: "4251ce524a50a1a091b3206e9f4d72f2d6fa2dc6e96b3ad2836eb42a2f5f300c",
  ],
  "kernels_optimized": [
    "sha256": "f4ab115275314484ef473ed312b9d6a845b8be10c41f490269c6b49a614100e6",
    "sha256" + debug_suffix: "513f210bf40ad3fdcbe2a636c582c404e638d6f93f01d4f6a0e6d8c7d333f09c",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "42e5dc2c5d670a968c8c81d661abe7540c62b55c508f7327eb90a7a6d8d93a1d",
    "sha256" + debug_suffix: "6e62a478a52fbcdaf01c1c8cb04fd480130a7f273aac6905e5c0c5a82ed6279d",
  ],
  "kernels_torchao": [
    "sha256": "74c7a6276cc3f89d03c079cbbb4b90ada9f5c82706b573cf9539c55009c0981d",
    "sha256" + debug_suffix: "5bedca20c2d012ae6c25c691d4adb5b8fbd8edfd5fdd8ef70fd2ab8b14ccdc09",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "1b579099f16ed8a3178f72b2824e5a9a9ccb76dd816da95f79f8777944840c8c",
    "sha256" + debug_suffix: "75c880444857db1fc6f2de12308a879eecf307623477ddfadb1e909d8ef94706",
  ],
  "threadpool": [
    "sha256": "3707ad0d4fb3449549c30de285d6399907e8c86d10c11ddcfe6f7944ce363dd4",
    "sha256" + debug_suffix: "4a8c7591bbdce2fc74dd3c04a7273eec425f2a3ac3921aa879985c3bfe770c8c",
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
