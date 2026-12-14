#!/usr/bin/env python3
# Branch-only runtime and coverage checks for the PyTorch 2.16 RC4 canary.

import sys
from pathlib import Path
from xml.etree import ElementTree as ET

OFFGRAPH_FILE = "backends.cuda.tests.test_offgraph_kv"
PACKED_FILE = f"{OFFGRAPH_FILE}_q4_gs32_zpf16"
REQUIRED_CASES = {
    (f"{OFFGRAPH_FILE}.OffGraphKVCellCompileTest", "test_decode_and_prefill_from_two_tokens_lower"),
    (f"{OFFGRAPH_FILE}.OffGraphKVCompileMemoryTest", "test_compile_memory_does_not_grow_with_declared_capacity"),
    (f"{OFFGRAPH_FILE}.OffGraphKVCompileMemoryTest", "test_a_copy_of_the_storage_is_rejected"),
    (f"{PACKED_FILE}.Q4Gs32Zpf16CompileTest", "test_store_and_attention_use_the_storage_in_place"),
    (f"{PACKED_FILE}.Q4Gs32Zpf16CompileTest", "test_fused_store_reads_the_projection_in_place"),
}


def passed(case):
    return all(case.find(tag) is None for tag in ("error", "failure", "skipped"))


def verify_cases(path):
    cases = list(ET.parse(path).iter("testcase"))
    for classname, name in sorted(REQUIRED_CASES):
        matches = [
            case for case in cases
            if (case.get("classname"), case.get("name")) == (classname, name)
        ]
        if len(matches) != 1 or not passed(matches[0]):
            raise SystemExit(f"Required exactly one pass: {classname}.{name}")
        print(f"[torch216-canary] PASSED {classname}.{name}")
    sdpa = [case for case in cases if case.get("classname", "").startswith(
        "backends.cuda.tests.test_sdpa_varlen."
    )]
    sdpa_ids = {(case.get("classname"), case.get("name")) for case in sdpa}
    if len(sdpa_ids) != len(sdpa) or len(sdpa) < 64 or not all(map(passed, sdpa)):
        raise SystemExit(f"Expected at least 64 distinct passing SDPA varlen cases, saw {len(sdpa)} cases")
    print(f"[torch216-canary] SDPA varlen: {len(sdpa)} passed, no skips")


def verify_runtime(backend):
    import os
    import re
    from importlib.metadata import distribution, version

    import torch
    import torchao
    import triton
    from torch._inductor import metrics
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen
    from torch._inductor.runtime import triton_heuristics
    from torchao.quantization import IntxUnpackedToInt8Tensor, IntxWeightOnlyConfig
    from torchao.utils import TorchAOBaseTensor

    assert sys.version_info[:2] == (3, 11), sys.version
    assert torch.version.git_version == "3136e671b6655d0fc6b0ac390914ce030fdb473c"
    assert hasattr(PythonWrapperCodegen, "_get_autotune_storage_arg")
    assert "not launcher.store_cubin" in Path(triton_heuristics.__file__).read_text()
    assert triton.__version__ == "3.9.0", triton.__version__
    assert torch.cuda.is_available(), "No usable GPU"
    ao_dist = distribution("torchao")
    native_ao = {
        ao_dist.locate_file(p).resolve()
        for p in ao_dist.files or ()
        if str(p).endswith(".so")
    }
    if backend == "cuda":
        missing_native_ao = native_ao - {Path(p).resolve() for p in torch.ops.loaded_libraries}
        assert native_ao and not missing_native_ao, missing_native_ao
    else:
        assert not native_ao, native_ao
    assert issubclass(IntxUnpackedToInt8Tensor, TorchAOBaseTensor)
    assert IntxWeightOnlyConfig(weight_dtype=torch.int4).weight_dtype == torch.int4

    if backend == "rocm":
        assert torch.__version__ == "2.16.0+rocm10.1"
        assert torch.version.hip == "7.16.26385" and torch.version.cuda is None
        assert torch.version.rocm == version("rocm") == version("rocm-sdk-devel") == "10.1.0"
        assert version("triton-rocm") == "3.9.0"
        assert torchao.__version__ == "0.19.0.dev20261214+rocm10.1"
        props = torch.cuda.get_device_properties(0)
        assert props.gcnArchName.split(":", 1)[0] == "gfx950" and props.warp_size == 64, props
        assert "gfx950" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
        assert triton.runtime.driver.active.get_current_target().backend == "hip"
    else:
        assert torch.__version__ == "2.16.0+cu132"
        assert torch.version.cuda == "13.2" and torch.version.hip is None
        assert torchao.__version__ == "0.19.0.dev20261214+cu132"
        assert torch.cuda.get_device_capability(0) == (8, 6)
        assert "A10G" in torch.cuda.get_device_name(0)
        assert triton.runtime.driver.active.get_current_target().backend == "cuda"

    x = torch.arange(32, device="cuda", dtype=torch.int32)
    y = torch.compile(lambda t: t + 1, fullgraph=True)(x)
    torch.cuda.synchronize()
    assert metrics.generated_kernel_count > 0, "No Inductor GPU kernel was generated"
    torch.testing.assert_close(y.cpu(), torch.arange(1, 33, dtype=torch.int32))
    if backend == "rocm":
        # Reject accidental host or image-base HIP after an actual device launch.
        prefix = Path(os.environ["CONDA_PREFIX"]).resolve()
        hip_paths = {
            Path(line.split(maxsplit=5)[5]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if re.search(r"/libamdhip64\.so", line)
        }
        assert len(hip_paths) == 1 and all(
            p.is_relative_to(prefix) and p.is_file() for p in hip_paths
        ), hip_paths
        print(f"[torch216-canary] Loaded HIP: {hip_paths}; SDK: {os.environ['ROCM_PATH']}")
    print(f"[torch216-canary] device={torch.cuda.get_device_name(0)} "
          f"target={triton.runtime.driver.active.get_current_target()} "
          f"torch={torch.__version__} torchao={torchao.__version__} "
          f"native_torchao={bool(native_ao)} triton={triton.__version__}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "junit":
        verify_cases(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in ("rocm", "cuda"):
        verify_runtime(sys.argv[1])
    else:
        raise SystemExit(f"usage: {sys.argv[0]} rocm | cuda | junit PATH")
