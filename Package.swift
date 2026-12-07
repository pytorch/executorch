// swift-tools-version:5.9
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

import PackageDescription

let version = "1.6.0.20261207"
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
    "sha256": "4cd318781a06220b870b670426eb699a79e31edda77c96330d9bd5b2bc1e8822",
    "sha256" + debug_suffix: "0930c69dd05e9be24915998def50bfa5b7cefee9fed7236999bc8c59961b1ae9",
    "frameworks": [
      "Accelerate",
      "CoreML",
    ],
    "libraries": [
      "sqlite3",
    ],
  ],
  "backend_mlx": [
    "sha256": "1284e1d7864ccd29526b95b0515e070f46200a6a79e23f8bdbab3597109ae31c",
    "sha256" + debug_suffix: "988f8a1f6459e10e26cc90f73eb844d1fa56e691ef2743d558a409725572abc2",
    "frameworks": [
      "Metal",
      "Foundation",
      "QuartzCore",
    ],
  ],
  "backend_xnnpack": [
    "sha256": "14d75dd79a29a536bc9ed7ea103d75cd5ed0959a500cff7ac15827ae572a42c6",
    "sha256" + debug_suffix: "3491f2837d5cec1320e61fa0bd692494e79c4af2c622affbffc9f941b4f15f72",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "executorch": [
    "sha256": "40c396429619f152de8559b95d1b1432a55819f4349a607ba81f478481c98c27",
    "sha256" + debug_suffix: "1b316443e796d5bd28c9c4bd6969387141475daca580c8238e4d72d02f388795",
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
    "sha256": "91d161f32cb719d7e573165d41ce10ede19017d2ebede46df584d712e1d67bcf",
    "sha256" + debug_suffix: "b7641bcb331b64cacd93dbe3ba571189caeda9fd2d2228952e3eb34b5e3cba62",
    "targets": [
      "executorch",
    ],
  ],
  "executorch_llm": [
    "sha256": "98b91c2ef8766a8c30e87902561d75852bebee89a3546a704067457f224371ae",
    "sha256" + debug_suffix: "90d9957b41161a4296ecdf3f3fb052b3db304f409695762b3777f1921bd961b1",
    "targets": [
      "executorch",
    ],
  ],
  "kernels_llm": [
    "sha256": "4e5eca9d63010a597851d1d2a3ecd723698a6ef26887578397c87b169b8c33ff",
    "sha256" + debug_suffix: "a0d1fb125b453b4c699368c137165506f364b46205776eea77a82e9bd807c97c",
  ],
  "kernels_optimized": [
    "sha256": "7272250ca06a54d3f2cba62d6bb832328dbec6ce3373fcc429931d79df226f9a",
    "sha256" + debug_suffix: "6c85327204fb0af06f70feeb4e697794499ef5e63d31dad9e1db8b2ebaaf7dff",
    "frameworks": [
      "Accelerate",
    ],
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
  "kernels_quantized": [
    "sha256": "be99440d6fc439022df80e1a9f7538ffb1d78e34f0a1dd8d38585dca3d696480",
    "sha256" + debug_suffix: "469fc19215e983b6b504b19641f0192ee3c52c28a3aaacd2970c1c7dff9debbf",
  ],
  "kernels_torchao": [
    "sha256": "92709983eef9151f27de1212f9c384309017e66ecb7a3a905a20495156c8dec9",
    "sha256" + debug_suffix: "60af2b9b83b80435d072e9e4c9a8283c2d303f0f3824ac15ad967c988bc9290d",
    "targets": [
      "kleidiai",
      "threadpool",
    ],
  ],
])

let targets = deliverables([
  "kleidiai": [
    "sha256": "b9d28c6f87a1e00d8b2d766064a8b3ff4ea51dedb97f4ea7ac6dee30fac95a20",
    "sha256" + debug_suffix: "4deb4d475bec1727939e360574ed3f5147dffab1395994f719be0c57a8901ad0",
  ],
  "threadpool": [
    "sha256": "6ffbf1c0ccc6b18e614fc2a8f9e95174be9b773f9809c73d9414e11d459b58ec",
    "sha256" + debug_suffix: "f07e620c518dd89d0a51ed7857bb1557069f5b6c3b1dcb96de88013f5c18732d",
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
