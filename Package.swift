// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261229"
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
    "sha256": "7cd23218024ecff7538e9960737747e768aa3c289278e80beecef0ce1f21cb07",
    "sha256" + debug_suffix: "5eb59f893645996f70a74e0e15310d854cb9378f58b6c8add8a3cc27a9e3fe70",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "a8ca793e9e8f2231c73ff8198c2bcf7f37e064e0f4545d4f051d44fe2939359f",
    "sha256" + debug_suffix: "4dbb3524d169df829e9d9b4088d276ef0d7003ca6e729d68b2f32b33ac790c8d",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "3ef9b11c9213295d54dadfd6616f0b1b8172668e2eae2d74ea030102b9ec86a1",
    "sha256" + debug_suffix: "031caf000094651af096d69981675a887c77f6cd9a969361822c670513b06bef",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "77f43234d2c6b4b55f5115023afc199d0bce7b9c0ce6767c336b388f8b2f484d",
    "sha256" + debug_suffix: "7debc5b460266d61f1c817fc733ce65a0970fd315c33e318f7690d80e92e72e5",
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
    "sha256": "f0bc5dbe0217395dad2007a2b3de77661116dac96ddd5feb8289f079bbf2945a",
    "sha256" + debug_suffix: "1ef99101516170663c92e003476b751815021ab4ccb70de782cc417deefbdfc5",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "08d1ddc75d180f947ee2b8f320bfae374ec9b850b148ca976a871fe3fcad3be7",
    "sha256" + debug_suffix: "65235207363f297b3aa7b5c762b240eb6d18fe22cbfbef7bc41f9e62f0da0363",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "3d98db3a1c917fff595e359edc6d274cf221a638f45e565e30b623f0368bcc01",
    "sha256" + debug_suffix: "6630e77551a4b4eb96a28300db30d77c273798a7cca9835d17d0795f4402c891",
  ],
  "kernels_optimized": [
    "sha256": "8a01d85bcf7735cfc8110f5bb2366a7619746ab77498d52167937fced3b8fda3",
    "sha256" + debug_suffix: "b11ff04e9be57618b28eb6b70b214860c4cb262e30e293dbc4c88aad3165c232",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "53d7f9412ee2d0f8abef40b815428ef5a7b0e7a3d27aaa48e4375ae221f00eb3",
    "sha256" + debug_suffix: "9e4ccf836a5bce806e9b3672b0852bf00c66c4d7157fea4db50cb364c41b69a0",
  ],
  "kernels_torchao": [
    "sha256": "a6f5df0074822fe59145f4b208549589ec199cb5c82f94fbe98c1ca132737945",
    "sha256" + debug_suffix: "fb165d23a926864e74a7ede8fe56cca2c07a4cf2dbbd212acb8dd7b38e5bff34",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "5ada306a094ce155a14d4425f9592e45c6ecd843ae7581f2533c71308416bb35",
    "sha256" + debug_suffix: "4f4f682eb1dff73ba30a5deab2059861a01e18f78fbffb2efc6970db9c08d4b4",
  ],
  "threadpool": [
    "sha256": "7a83c123cead9e16d9805fa0f1d297d22c3cc82cce8510ca4168656af4d95e50",
    "sha256" + debug_suffix: "e1939f5920f2bcf75be3fecc1f9d235b7768f0aa3b39efbae593efb12a6d40c3",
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
