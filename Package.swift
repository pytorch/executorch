// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20261225"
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
    "sha256": "84627db31ef1a50bf359a1ecfc9653ec62755a1d978b071e382ea3f7346ae570",
    "sha256" + debug_suffix: "7dec3b154548886e4a7fc60ebf648445d6b5fb70dbd8d672ec065de9c1396a9b",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "73750332e221a0bec1fe765f25a5231846b921bceb0325eb6c88a3bc2819ebb8",
    "sha256" + debug_suffix: "90b3bef87d630a68757e687264a5e89e12611cd15eef20ef7e2436f4555e916e",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "535d4f5dde2451442abd0b6cdd8d646aa5c61ae8c07c40209ff9c2d69b193739",
    "sha256" + debug_suffix: "17cebb4cb75d3b4b9a9bf981d040ed98135838d78de96c44507972e4a86dd6a7",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "6205b697c13f6310bcfecae7d56d9223d33861f1d5cd49790c57a117f9237147",
    "sha256" + debug_suffix: "032e1238e493746b1f4ed3210a0e94cba2b5a81e788dbe880496ee232f5e6bcd",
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
    "sha256": "33703bd2b184cd1dfba20da362cfdd17b6dd2a6e76ae170f2ef36a719e4d0509",
    "sha256" + debug_suffix: "6607d8fba1ce1a0abca94703adcfbef67f7f5f3880f7f7d73b6e857be2647af5",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "6a35996c3e0788faf26d33c0e9c62603f28780b1a45cf4c0f74ee57e31ad563a",
    "sha256" + debug_suffix: "7c3901184aaf9bc1f25b524d4d7e8e61157f70805dc6d67f044cdc7f61d986f3",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "e82e2fa94954e63c8833034334d2eb94d279066dd3b9358ae2a8fbb25d08fa49",
    "sha256" + debug_suffix: "0b5e3b64a088349ce9bacc220e6b83e92bf21ba49057e2bf84394c1025380255",
  ],
  "kernels_optimized": [
    "sha256": "34f9ef01186e0f272a2fce4a0d8456bc8e1e2e3a561d8fd729a48e3b07563eca",
    "sha256" + debug_suffix: "cdaf05b11e2ccbe710a6801c893b3aac80f35bc3b4844153bcf789d6a6ce8152",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "154efb47a496d64308950e9643ffd29035e21a2eb1e753a75755c3d328524377",
    "sha256" + debug_suffix: "6bef1c0c8966505b0651769a11d88154b7dd0b4fbaede8529828fd435e086a5f",
  ],
  "kernels_torchao": [
    "sha256": "d10d1ddf3f2de012d8a366cf7cf4f6bdacc435dc5e891fbba54aa15a42890a92",
    "sha256" + debug_suffix: "1b148d0c0d84d065f17641d73b691771d8824288d3b5f9811abe61204aeadef5",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "778efcc8ab0bbbe8139bddc46019e4ce47c9ff3f1fe64368214b17a80fc8c112",
    "sha256" + debug_suffix: "f668ee0e9638c63573ca9f33e531229736671caf91a7cc3d7686981b70eeae5c",
  ],
  "threadpool": [
    "sha256": "31964d60b29d6b204ed95f587e7a3c836b2377cf26e8832518946e32a8911c2d",
    "sha256" + debug_suffix: "eb538f19bc2d8f4d4de92c2361cf677bd7a6e7466adc0188da54dd437716ce06",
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
