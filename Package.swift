// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20270102"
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
    "sha256": "a5d00a32c4bbb1b3f947b2df7f7b02d5c6baf8ff0c8241ac1d414abf53ecf7fc",
    "sha256" + debug_suffix: "9bde3cdd0243c11969d8bdffc581501cddb6b013fc1b2b9520a1c90d7176e4da",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "7b420ac8ba93f3c87402b0e63672ece0112d7d2981e7d1a6701ae31402b7e6ca",
    "sha256" + debug_suffix: "fe94e490d155c7d93d9375b45c9575492ea45d22f1784ae089fca3d42cfb7d36",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "5d247df6e86c8a0439280830d6cd1dd9eb563722d27cfd4c8de6a607c6c0eca6",
    "sha256" + debug_suffix: "1a5c799a07f2d66d8b9066c0588f496e6ef85d2af601860dda2f16f3f7eeb01e",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "4a4033c782a439ed7f6a646ab5c1225b196ae3c79de81a24485859b4cbb0036e",
    "sha256" + debug_suffix: "66ea8f90b55fb15b62852bad5a2754fcc8fc7677b98a49e92a386db96fc1bd34",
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
    "sha256": "928a98a7309bd656162cd165e8b3c1955a712d361c16e544d3044e8fd3135e21",
    "sha256" + debug_suffix: "b923caf5890d162b16d12c018202652f47dfcdc3de877e6d4fae41c30e7a3f22",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "5e271abce8b1e77e8010d172728af9f2377cc2bd9c833389f1ed676ca69cc2fa",
    "sha256" + debug_suffix: "65677f5fe4bc5b08f668a7dd16f028a1c447f89c7c9becd9b8ff7970fdd2afb5",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "012a760100c8eaf417aebd731c64ffbb18df172d01b1628d250931a5c20f4843",
    "sha256" + debug_suffix: "4cd1a31b79ea0696527974d6c3c15b2308fc75ad74a42bc2b62691b4adc29722",
  ],
  "kernels_optimized": [
    "sha256": "baee643865db5c23a13f08fbb1bc555c2ebce374663d8f044964b2f5174a0e2c",
    "sha256" + debug_suffix: "b8378e4d4ce6514b8c6d2b115b85a0243041306bcd86afe1847684304df6212a",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "f7760d620579ba02bb06a3ad999427c6a36c203cdcb1a7bd42ce80c0ec2f4d31",
    "sha256" + debug_suffix: "5bb3c45834f6c14d295b91f3159f374b3efa4fd1254dcdb44ee78b511b8b13aa",
  ],
  "kernels_torchao": [
    "sha256": "ec063e6a779e529afb61aaacd4876b14b74ecb2a3f3008dea9b67ab15e8646db",
    "sha256" + debug_suffix: "0e1f892133c597b3466ce493472b02590f7b2831051cb078f8182308f55145de",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "f9ee3492e9196633727a580f464007be709ccfb2d41b90ec1af257ac2b3a1efa",
    "sha256" + debug_suffix: "dc441f338049c4a243f21a40d1fc1c33227f7a99423ab5d8c1f7d39df5191227",
  ],
  "threadpool": [
    "sha256": "7dcbb1330bb866552703342d8ad2e4e1bb9afff23d48b6149ff15782397d9d7c",
    "sha256" + debug_suffix: "fad89583d7884f1fa66a7b4cc5064a84ebf4f4d821c6dd4e50cc27c80df2f5fd",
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
