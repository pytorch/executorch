// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261203"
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
    "sha256": "ebaf8b89e3ad613fdeda43fb8da10ffc98dcef51e663656efe39440bed61a390",
    "sha256" + debug_suffix: "a7c47af02bf4e6ca8f00a5fc9fa77a13808432e76636ffd4ad67013b9cdcf25e",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "f5035e882bd9c91d50a2ccdfd8111ce1acab9a72fd59156ab89c54d99dfef53d",
    "sha256" + debug_suffix: "27ba0f48bc006b64ff8c209980e9ef7e76172afa9ce5c7087f93f7a6296ec177",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "2fb0b85b56214842d4f0f20dc3b3d881c31ebbc9fbc17d8705bd40fbada1509d",
    "sha256" + debug_suffix: "506b4c6d298d607ed12febeeb375fe689e5661a31e6d2accb7ca8234cad87ec1",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "43e2571e2f930134b24bc9a9a80f21c76bbd4bd76fc317f866d59140e656a8e1",
    "sha256" + debug_suffix: "b110f0ebc5ec0e5e703694d43cc98accea814290331eb4679e32c67dd011420a",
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
    "sha256": "a6bd469ed5ef313c73ecf112b9337320d6cb0628fe385bc8f3d5756d37a16cd5",
    "sha256" + debug_suffix: "b4726e275bf887c2d00b5008607a300a5001aa860b02d989b52014d93d5a217e",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "768aa43fcd787acf1398b85f0d784aac6f864d20e8b61f62e59dac5cfdeaccb9",
    "sha256" + debug_suffix: "cdf6a94c76301447c1c623f1adf936e94b9b925ceb84f87139b1171bfb08e2a7",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "12994bba9fab5e5ac1e63e3ad74f6a9288eef7233d2563890d5d7d1ccabc50e4",
    "sha256" + debug_suffix: "f0a0e1ef6aa21f69e6b3ca2a0b9d27192c83eb929ec74bc0a3170bed11cae18f",
  ],
  "kernels_optimized": [
    "sha256": "4b6ea5d5da7705f6d59dad5c04ffafb8266b3bed232886386e59bd5c8d2a0c7f",
    "sha256" + debug_suffix: "3adf7a7be248f7e588e97bf27798e1171f046c129908074ae5790b025570a935",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "f5a167818e5a344d8bc54da52d831c768e674c6ddd06926059ea1be48a86f835",
    "sha256" + debug_suffix: "441eb7265eda26e67d2afd08b14ee4f2ba6b9b9cc4dbe722c56032053a86e794",
  ],
  "kernels_torchao": [
    "sha256": "723ba1b9d552ee5b9c4921d4550728a9816776f45f884182444e1ada4ccdf5da",
    "sha256" + debug_suffix: "b08a0c1d801779463ef5e38ba5db6159109e8b6a068649cdac46b3c0341bceab",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "253ee9ddc05cf57afb1e40fa079c641ff196d9246c0ff0d474dfafa36cde9aa2",
    "sha256" + debug_suffix: "f1d7eb386817395c46f2c2a9a0900f419e7fd40903d17a36b92a58b8707220fb",
  ],
  "threadpool": [
    "sha256": "8dff97b6d3687a1c7c80b72923b495efda22491856ea4c33555b4e28bd0682c6",
    "sha256" + debug_suffix: "a208be18988bc966acd16e603d0bf6fd5ce65c4725c8049dea37de29815b8633",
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
