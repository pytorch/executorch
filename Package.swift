// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261213"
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
    "sha256": "aa95563a68e94d25eb0196c3c73fd3809ba6cf06b64691b68ac711ffaec9345a",
    "sha256" + debug_suffix: "ef8928171eb956169cbc77f88c534d0a32592717bb7bd86d35a31df254239590",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "d1cd989eea60a6e704005699589980f48e3d3780d5bf1ea3ab942db35bfb3981",
    "sha256" + debug_suffix: "0d50fd3938b165dc368ec97791b9f0867fc7e7381e3d55202729aed66f65d2db",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "a06a048099fd1a9216c3b659ea174f40c5333e81a301a05998de444a00e44086",
    "sha256" + debug_suffix: "82f10fd92cd6236a8d0bfe21df7d8991bcebe8f8678ff0927348429ad321af7f",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "26675010158688de43c1034b36940e5152a6973cc19246e6f0268f827a214398",
    "sha256" + debug_suffix: "29170796dd263160559cfcd707f35ab15a665180607e6e132cc75bd1736de039",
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
    "sha256": "b74d304c8b35f226129535dad97a7f3a6230d6c3898352a62f7e29c38ef86bba",
    "sha256" + debug_suffix: "94dc91e7e057f13ff5b24bf92f044e261b8ece28d6d7b8e3076bb06dbdf5a291",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "39e2d2e4fd91d248f9c11ca4e2ba1c226201dfed32b057bd67ae99babed1f7fd",
    "sha256" + debug_suffix: "311d8930daf3c744172d1185d51d6e4e2ff9382ae6b9286b7083f2ca0047a87c",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "7629ad8dc20c1a031e2b56beae8b83135af9c5481683e3224fb30632771a1327",
    "sha256" + debug_suffix: "e7ba018db41aa7e574fb8f72a6693e8bca169ff37bf7137f3d13d251c25da49f",
  ],
  "kernels_optimized": [
    "sha256": "b927379d2d78b89775c886287c88690565524bc6a087cada4294b4ff33c8ef72",
    "sha256" + debug_suffix: "20e61d400cc8d57a2c45e760ba8f9da95cb40e2eda474c502f10d4890f041363",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "5d24cbaa01cbff5764566d9f9e8b5fe91a05dc55dc279bac1978df780618f8ea",
    "sha256" + debug_suffix: "8a71eea859b0e4fdfe9a7dd82d4d85370df130cdbe03e4037d424b0d8d372c9c",
  ],
  "kernels_torchao": [
    "sha256": "4eee35eba26a923fc2b811d171c0b86d4bec0d7fb3edc5173f44cfe8fe704a47",
    "sha256" + debug_suffix: "2fd9fc974e7bcee25c37981d975f21ff9e1d8862fbb69de7197ba1036970b2bb",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "a53fcf43ad749d4c9890b33b870103402746811ff0f4c8d3e2ed06ca30a4f3de",
    "sha256" + debug_suffix: "cbf82eb5b0981f7751e22737f0e9f451fb2e82202296f33e266d7dcbb44bbd0d",
  ],
  "threadpool": [
    "sha256": "06049cc7e16def435d3d7c68bbc8210a7a91f01c489829ca62b7ec1fb59e9f8c",
    "sha256" + debug_suffix: "199b7ce6b2bef40c9d981281897efbfe2a13dec4487e99a5aa0b82f4ddef074a",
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
