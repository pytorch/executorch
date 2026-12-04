// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261204"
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
    "sha256": "e46da89566fd778a7c98f928d6877e98a852a85d538720e8064427a11dd45199",
    "sha256" + debug_suffix: "647abb6f80b07bb83f1e6155a1e2da6265c363599723821b842b291bf659d945",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "869b5b86b0c52e1aaca5c884d2d758c69526ca3f2a9f91f081a2f9c9e019656e",
    "sha256" + debug_suffix: "3087e7506c57ecc58a3400b0a3491eebba2b2c5e129310fc586773314a5b0262",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "4a5c30cce326f1a727075906175848f8c4731a16f5539452af8abe6a735a4c93",
    "sha256" + debug_suffix: "85834afb4bba81ac3bf0d51bd3518d15d13277156df5155ac9eb371d53457cf5",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "5f18522e6e63251b41501706f4228a9122789d32cee349f6bba0630e80244587",
    "sha256" + debug_suffix: "d0f2f14a8cd53ddb6e61d5db7e604f70b0aebde043156ba95134095efac87463",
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
    "sha256": "d188db335b542deb4df48504e45709390405a00e3e3033339c7f98f3804db5b0",
    "sha256" + debug_suffix: "a0846d8629cd69cb454349a4e39f29303d0ee49e70a9f3121610052a9724172c",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "a96768063d2d97a65c0cda64bf0f2ce4e7d0bd1f1c43ccf956046e771b1e30bf",
    "sha256" + debug_suffix: "9676fc368699d84825175b86e5f34b1348eebefc837577a8d30bf56658591d7b",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "c83695e954f6de31766109ffd0cf69eb7e75482b5d58cf4ee3bde029c344227f",
    "sha256" + debug_suffix: "d4699257f9f08325947fabb0d4f18eb1038b11613dd5463d1c62a21d623a3595",
  ],
  "kernels_optimized": [
    "sha256": "2819ea1591093453bc017227ce279da5267bf163310f43c46342f7295978c1ce",
    "sha256" + debug_suffix: "ee6f416234ba7ba6709777ee96f3ab4464206e6560e5627c2e8cf3dd16ae0eca",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "d145d2909f58faf964ab7ef36c09fff5a833f23dc051511c1ffa5455335facdc",
    "sha256" + debug_suffix: "5a1b4ef39dcad6bfc7277a597bbe225faacd2964f02d96ca457d478c62f2efce",
  ],
  "kernels_torchao": [
    "sha256": "40840db2473003534762eb826dacc40dd56046d3b2f889781448a8a675887ec1",
    "sha256" + debug_suffix: "28d980a06ac1ef9c8854478a84b0052cc348072c7a8cdeec0e0efdb5434b1a0f",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "9a128658e3eca887c0eb74c3e26ffe34b4e89e6d72de56b2ba002f5b2d2c7b35",
    "sha256" + debug_suffix: "53f43cb4ee154a41673d005bc5384616be263502103d51981fe4b777d208b995",
  ],
  "threadpool": [
    "sha256": "755769218b59234666a9bab1858bbb7b2a8c40c736019bb845d45cb596521d6d",
    "sha256" + debug_suffix: "254ab642b77f296561f97adc5abc1891aad636713829132e13c000c12114248f",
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
