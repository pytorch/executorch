#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
"""Structural validation of a built CMSIS Pack archive.

Asserts the pack is well-formed before any consumer attempts to build
against it: a PDSC is present and parses as XML, the runtime + kernel
registration sources are shipped, no duplicate or leaked-Python
entries, every <file name="..."/> in the PDSC resolves to a real
entry in the archive (or a directory prefix covering one), no
component identity attribute exceeds the PACK.xsd 32-character cap,
and all declared licenses have SPDX identifiers and their files are shipped.
The bundled FlatBuffers and LLVM licenses must also be declared.
When the CMSIS-Toolbox `packchk` is on PATH, the pack is additionally
schema-checked with it -- csolution/cbuild parse the PDSC leniently, so
without packchk a schema violation only surfaces at keil.com ingestion.

"""

import argparse
import re
import shutil
import subprocess  # nosec  # noqa: B404,S404
import sys
import tempfile
import xml.etree.ElementTree as ET  # nosec  # noqa: B405,S405
import zipfile
from collections import Counter
from pathlib import Path

# PACK.xsd (CsubType / CidPartType): component identity attributes are capped
# at 32 characters. packchk rejects longer values with error M511.
_IDENTITY_MAX_LENGTH = 32
_IDENTITY_ATTRIBUTES = ("Cclass", "Cgroup", "Csub", "Cvariant", "Cvendor")


def validate(pack_file: str, *, require_packchk: bool = False) -> None:  # noqa: C901
    with zipfile.ZipFile(pack_file, "r") as z:
        names = z.namelist()
        names_set = set(names)

        # Use explicit sys.exit (not assert) so `python -O` does not
        # silently strip these critical checks.
        pdsc_names = [n for n in names if n.endswith(".pdsc")]
        if not pdsc_names:
            sys.exit("No PDSC file found in pack")
        if not any("runtime" in n for n in names):
            sys.exit("No runtime sources found in pack")
        if not any("RegisterAllKernels" in n for n in names):
            sys.exit("No RegisterAllKernels.cpp found")

        # Build-tree-sourced files: copy_sources.sh takes these from the CMake
        # build dir, and a pack without them compiles nothing on the consumer
        # side (a skipped cross-compile step once produced such a pack).
        for required in (
            "include/flatbuffers/flatbuffers.h",
            # Redistributing the flatbuffers headers requires shipping their
            # licence; a pack without it must not be published.
            "include/flatbuffers/LICENSE",
            "include/executorch/schema/program_generated.h",
            "include/executorch/schema/scalar_type_generated.h",
        ):
            if not any(n.endswith(required) for n in names):
                sys.exit(
                    f"Missing build-generated file: {required} "
                    "(was the CMake configure+build step run before packing?)"
                )

        if len(names) != len(names_set):
            counts = Counter(names)
            dupes = sorted(n for n, c in counts.items() if c > 1)
            sys.exit(f"ERROR: duplicate entries in pack: {dupes[:5]}")

        py = [n for n in names if n.endswith(".py")]
        if py:
            sys.exit(f"Python files leaked into pack: {py[:5]}")

        pdsc = pdsc_names[0]
        content = z.read(pdsc).decode()
        try:
            # The XML input is the PDSC we just generated and ZIP'd,
            # so it is trusted; defusedxml is not pulled in.
            root = ET.fromstring(content)  # nosec
        except ET.ParseError as e:
            sys.exit(f"ERROR: PDSC is not well-formed XML: {e}")

        # Precompute every directory prefix that exists in the archive so
        # exists() is two O(1) set lookups instead of an O(n) scan per
        # <file> reference (the PDSC has hundreds; the archive has
        # thousands of entries).
        all_prefixes = set()
        for n in names:
            parts = n.split("/")
            for i in range(1, len(parts)):
                all_prefixes.add("/".join(parts[:i]) + "/")

        def exists(ref: str) -> bool:
            if ref in names_set:
                return True
            prefix = ref if ref.endswith("/") else ref + "/"
            return prefix in all_prefixes

        missing = [
            f.attrib["name"]
            for f in root.iter("file")
            if "name" in f.attrib and not exists(f.attrib["name"])
        ]
        if missing:
            print(f"ERROR: {len(missing)} PDSC file refs missing from archive")
            for m in missing[:10]:
                print(f"  {m}")
            sys.exit(1)

        too_long = sorted(
            {
                f'{attr}="{value}" ({len(value)} chars)'
                for element in root.iter()
                for attr, value in element.attrib.items()
                if attr in _IDENTITY_ATTRIBUTES and len(value) > _IDENTITY_MAX_LENGTH
            }
        )
        if too_long:
            print(
                f"ERROR: {len(too_long)} component identity value(s) exceed "
                f"the PACK.xsd maxLength of {_IDENTITY_MAX_LENGTH}:"
            )
            for entry in too_long[:10]:
                print(f"  {entry}")
            sys.exit(1)

        # License metadata: pack indexes and tooling read the SPDX id from
        # <licenseSets>; every referenced license file must ship in the pack.
        license_entries = [
            lic
            for license_sets in root.iter("licenseSets")
            for license_set in license_sets.iter("licenseSet")
            for lic in license_set.iter("license")
        ]
        if not license_entries:
            sys.exit("ERROR: PDSC has no <licenseSets> section")
        for lic in license_entries:
            name = lic.attrib.get("name", "")
            if not exists(name):
                sys.exit(f"ERROR: licenseSet references missing file: {name}")
            if not lic.get("spdx", "").strip():
                sys.exit(
                    f"ERROR: licenseSet license is missing an SPDX identifier: {name}"
                )
        declared = {(lic.get("name"), lic.get("spdx")) for lic in license_entries}
        for name, spdx in (
            ("include/flatbuffers/LICENSE", "Apache-2.0"),
            ("licenses/LLVM.txt", "Apache-2.0 WITH LLVM-exception"),
        ):
            if (name, spdx) not in declared:
                sys.exit(f"ERROR: licenseSet must declare {name} as {spdx}")

        # An extracted pack must be a self-contained Zephyr module, with the
        # same component guards and file references as its CMSIS manifest.
        zephyr_files = {
            n for n in names_set if n.startswith("zephyr/") and not n.endswith("/")
        }
        expected = {"zephyr/module.yml", "zephyr/CMakeLists.txt", "zephyr/Kconfig"}
        if zephyr_files != expected:
            sys.exit(f"Unexpected Zephyr module files: {zephyr_files ^ expected}")
        if "name: cmsis-executorch" not in z.read("zephyr/module.yml").decode():
            sys.exit("Incorrect Zephyr module name")
        cmake = z.read("zephyr/CMakeLists.txt").decode()
        kconfig = z.read("zephyr/Kconfig").decode()
        if '"${CMAKE_CURRENT_LIST_DIR}/.."' not in cmake:
            sys.exit("Archived Zephyr module does not reference its own pack root")
        for component in root.findall("./components/component"):
            guard = re.search(
                r"#define\s+(RTE_ML_EXECUTORCH_\w+)",
                component.findtext("RTE_Components_h", ""),
            )
            if not guard:
                sys.exit(f"Missing component guard: {component.attrib}")
            symbol = guard[1].replace("RTE_ML_", "CMSIS_", 1)
            if (
                f"config {symbol}\n" not in kconfig
                or f"if(CONFIG_{symbol})" not in cmake
            ):
                sys.exit(f"Missing Zephyr component: {symbol}")
            if f"#define {guard[1]}\\n" not in cmake:
                sys.exit(f"Missing Zephyr registration guard: {guard[1]}")
            for file in component.findall("./files/file"):
                if file.get("condition") == "AC6":
                    continue
                ref = file.attrib["name"]
                if f'"${{CMSIS_EXECUTORCH_PACK_ROOT}}/{ref}"' not in cmake:
                    sys.exit(f"Missing Zephyr component file: {ref}")

        size_kb = sum(i.file_size for i in z.infolist()) / 1024
        op_count = content.count('Csub="Portable')
        q_count = content.count('Csub="Quantized')
        print(f"Pack: {len(names)} files, {size_kb:.0f} KiB uncompressed")
        print(f"Portable operator components: {op_count}")
        print(f"Quantized operator components: {q_count}")

    run_packchk(pack_file, required=require_packchk)
    print("Pack validation passed")


def run_packchk(pack_file: str, *, required: bool = False) -> None:
    """Schema-check the PDSC with the CMSIS-Toolbox packchk, if available.

    packchk validates against PACK.xsd (via Xerces), which none of the build
    tools do. Missing packchk is fatal when required, while local validation can
    still run the structural checks without a toolbox install.

    """
    packchk = shutil.which("packchk")
    if packchk is None:
        if required:
            sys.exit("packchk required but not found on PATH")
        print("packchk not found on PATH: schema check skipped")
        return
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(pack_file, "r") as z:
            z.extractall(tmp)  # nosec  # noqa: S202 - archive we just built
        pdsc = next(Path(tmp).glob("*.pdsc"))
        result = subprocess.run(  # nosec  # noqa: S603
            [packchk, str(pdsc)], capture_output=True, text=True
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            # packchk puts the diagnostic text on the lines after each
            # "*** ERROR Mnnn" header, so a failure needs the full output.
            print(output)
            sys.exit(f"packchk FAILED (exit {result.returncode})")
        for line in output.splitlines():
            # e.g. "Found 0 Error(s) and 207 Warning(s)." -- capitalisation
            # differs between packchk versions.
            if "error(s)" in line.lower():
                print(line.strip())
        print("packchk passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack_file", help="Path to the .pack archive to validate")
    ap.add_argument(
        "--require-packchk",
        action="store_true",
        help="Fail if packchk is not available on PATH",
    )
    args = ap.parse_args()
    validate(args.pack_file, require_packchk=args.require_packchk)


if __name__ == "__main__":
    main()
