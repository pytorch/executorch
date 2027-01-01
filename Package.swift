// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.8.0.20270101"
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
    "sha256": "2454d44e7b96c2904e448c4f6a535563c066024e5e97f8e38ca1b02c458cebf1",
    "sha256" + debug_suffix: "9f16449be3d7930b4922d98211512971072fa11efcc9b0aff7ac597b60daf4e5",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "5e682aa9f8ae9fc646b42296db742b84834d787df001834e2c3d77b671a9ec23",
    "sha256" + debug_suffix: "b0b68391473b5292c669a1bf12c5befe7f50d5b2cf96603dd9801cafe919147c",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "7aa85dd6b4540177ee8b4c25df245dcec60ccce671565251d4f8d67cba3118d3",
    "sha256" + debug_suffix: "d74a3abdbae0a465a6e26a7b160e61c6cd61a175049830072717873d816c8997",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "6ea18c4c009a19c29a51775cb8851698523bd1a2e09808365000efeebf9b4e3f",
    "sha256" + debug_suffix: "f6fc1b50363625eeb60ee866556d23ae483b528b4eb6ebdc87f851ae238a1c43",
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
    "sha256": "462744a8736dbb8accf58ccc91b8c8db8b262b27fa33f7f3be07916faee884a9",
    "sha256" + debug_suffix: "6ab7dc46c2ce2b43a83e5a301480ec8002886196d7be81506956fd5707640e0e",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "d65b602402e898c6921bcacbc28f3129d9650dc4a8260ca8813e96b7b0f48895",
    "sha256" + debug_suffix: "c1c2f091f54167ef1ee0d9f2d59786255fc47935083a4f40233277cdcacdc170",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "154ff16080c12734044de008ffadda68fd03fe13d5852d8df2d15af084aebc9f",
    "sha256" + debug_suffix: "56923cf2d623eea0e58023e4c1229bf3d7857ae8ff7a35953091f250d9f9b458",
  ],
  "kernels_optimized": [
    "sha256": "f23c6633479dea2ac77153fba19e4cdf164d05ee6b58d329c5402db95a4daa96",
    "sha256" + debug_suffix: "3d7e11b734303334e46558adad7f810b2fd81abb4832b37f9feabb7eb8570a88",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "f2538c7bfed8b60761925772e1a154b7b7c39825e59f36a37d1d2d34eb16a5d7",
    "sha256" + debug_suffix: "324f10341270c1ef4292a2f5a0b4b0ab1de701da3b7a519ac37784ca0c6f2561",
  ],
  "kernels_torchao": [
    "sha256": "bf209fcf7e4c7fc1a05e794d182e003ed12c08793681dfb38064df224f68e904",
    "sha256" + debug_suffix: "a8dd15998e338ba284cd3c28f25ec5f009674d25d9fd56cc60880fdae1213596",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "cd6a3e0aa69be184bd6726f800f982d8d924683d512b80c8ffcbbfb0ad722536",
    "sha256" + debug_suffix: "a4365f2fd57511fadac11ff44bc0f63a3c6e1e5eb3b8008c8996f4cfdc47f048",
  ],
  "threadpool": [
    "sha256": "b653fa772a82728ded529439b03ff05325ee56c3f6749b70cc47eaf4d208902e",
    "sha256" + debug_suffix: "46c510098cb41804113712bb1a7ab545a6e0405df2a0f2632705d7f73027dae7",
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
