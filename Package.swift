// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261205"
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
    "sha256": "652f6fe132106a125b8438d8389eadf3712220e15ab434756f6ba3e7cfa15048",
    "sha256" + debug_suffix: "3347ef4c66752f8104c42435c267f20a11275a44859abf45bb6108a44f77149e",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "7bd77aa7e1a78009b86d2da6678598183ad9a1400476f0bba6953a8f1f4364fd",
    "sha256" + debug_suffix: "898e7c83372567efa90d6b1068623093bce6782d06f36e318b527d504cda52fb",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "69ff0144f9b8139865a65c6d51a82877b3f0360384ae9ee2988c142f8b9ba0f3",
    "sha256" + debug_suffix: "a16cba00c3547d7fe137787802413cdbc5cb529aa48531d2a56ad30b133cf05d",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "b4951b7db86c161b1e862f0247aa82ddcc54496a270f7fd3998bcd281e223d63",
    "sha256" + debug_suffix: "78b9e553a8faae0a7e8023c96f38f4d48f032ce3c416ea5b7d99e18f1167467c",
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
    "sha256": "d2edeabf24792d161fe309e87af1681ebb168082507fd26baeb0fc217ceac1a5",
    "sha256" + debug_suffix: "26a1fc65a5f91aba3319c9a55f035ef52318e2255fa611f0cf90906f0966bb77",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "5d819f0065e28ff1c08f8914483fcf96691af2658228e837c1e42ce689d87403",
    "sha256" + debug_suffix: "d78037b2ea000aa987f1834e357ec1fd4b8ae08fae5fc977d2b125c73b005744",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "528b992abe1dfac028e46459df8b76fa93a589d84b240c03622a1d348cf193ab",
    "sha256" + debug_suffix: "64391bc503000e8a676a3b9f8eb05692fc23f5e91b4c259c11109e555801a5ed",
  ],
  "kernels_optimized": [
    "sha256": "113c92cfd1ea163b76f35d6889c30b78c211502fa840312781e65fff7b52b8a2",
    "sha256" + debug_suffix: "392f3eedf68ad6db1d8c0e2e0ff2280a31b335faab313dd7f994bfb1babfa7e2",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "21d90926e901877e001bd09a4686a0f3086572f99410fd36beda45fa4655cb2f",
    "sha256" + debug_suffix: "b474ae83c529c1740ecd313a0ca2121fe112a699a8f43e75ff3487bd6c5c97f7",
  ],
  "kernels_torchao": [
    "sha256": "154a0169304af6cbcb24b66d9c08b893486dd7e8ece4f3d515afdd5050e07ebb",
    "sha256" + debug_suffix: "9b0e2059085d75d85a8bfca6832f44e5f918a753afa9da9e0f77374bf2452b95",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "054c8cffdb849ae7731d6ac23f61de9b3d46e0aceba993570480ceb4a25daeb1",
    "sha256" + debug_suffix: "71ac71a638f95f9728f10d088145477828aed5325be39887b019799d781a7a20",
  ],
  "threadpool": [
    "sha256": "327763b588ee77ad1b5234977b0b9706df5090abc0ad9e4ee9958237164dabab",
    "sha256" + debug_suffix: "ebb639f3706cab951e212979da065d650c53d88fb3bdad5fc0957f83638c8e65",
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
