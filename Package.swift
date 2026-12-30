// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261230"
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
    "sha256": "0e780271651c404a18959f8d28d6074453f9048bd3713b6e1e96f5f5b31288fc",
    "sha256" + debug_suffix: "7cc2d322f06533cef4b7b78dafa0cc4e89bc3f934fa0a413d96bb770d568d7a8",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "98cf5c948c4abf9369382b6b95e50ca3489e89ff501126d3b8d7c8ceca5d7a82",
    "sha256" + debug_suffix: "6f94ad2dfc736358ede28f833217d126fcf83237b58ca359abe9bdd5443df1ce",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "80335d6a5d62d68aefbd342d3f72e115e9246a73a48a35b92fb1458c5ef68c87",
    "sha256" + debug_suffix: "a710a30a3f3fb822858c0c2e525bc71b937e75238f4a471da6a679f9e50478ff",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "99c1ad4b58de0287bd6524cdde052dbfb25bf5fec09cf012459ec2b31849b935",
    "sha256" + debug_suffix: "3b99ca892e774ed2deace821a54dd31b115e3d29b2d15d9322c2e874e0091e1f",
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
    "sha256": "edc98686eec60f9082f6a075e13ad4f16b9de6de7360f7b87e7b37c97f0d82f1",
    "sha256" + debug_suffix: "df6245f71deac4a47f14deba4b4951ec45014f38da1cc9b314c98c6f4b8b4256",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "e573a04b52e5321b05461a1122d5618b86bff73b8e6415531b7c180402537d41",
    "sha256" + debug_suffix: "cdbcb0a2d3a84b6e13eee05bb2e6bd7cdeb2fddb5d3ddc125e89f45d9ef65d1f",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "8f7832ded0534974cb0d59b619521be707cd3fd1c360199c804fb3446a03b559",
    "sha256" + debug_suffix: "beb0de4f91781fc00aaaa77f3bdc9849e23953dec420c056196e07724f72c26d",
  ],
  "kernels_optimized": [
    "sha256": "f681a673f730aac2c4922b13b0a9f1c875a8e90943fa46c88a83953234754df3",
    "sha256" + debug_suffix: "fcb636f81c59d87e73780c177f4887b78f64369562003bdb17b296cd410d69af",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "0807c027447432c164447c0ea0f0051af6b7e372cd8c75cfb75c031637401c1b",
    "sha256" + debug_suffix: "23fbff9a3fb17fc8c5a349f9cb1194fb56e46c3199c56350bf3c5a784e02db11",
  ],
  "kernels_torchao": [
    "sha256": "974b9f05aae780955f188fc78c39ade7c18d4699e04cb7293613c1a7e5b11c81",
    "sha256" + debug_suffix: "542a74f28a40f6ddf7186c421f27e1dac48469bcaf578e306c4c2616b6b32ec8",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "143c86fa281414ba4935f9e52dc082058e910ad37b62471bca1927777ed18c27",
    "sha256" + debug_suffix: "54c2b232c82eba711c2a8adf51bf5f265f4be451e965c39d8032b9b62013537c",
  ],
  "threadpool": [
    "sha256": "05512582ada10585e2920081907a70e95efa7e225d26ae9bb87dac95f787637b",
    "sha256" + debug_suffix: "9efa1a0f77b022f50a69c6967fa60a5aaf5261e115c3761c52551fa4124a42e8",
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
