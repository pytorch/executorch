# Partitioner API

The `EnnPartitioner` API is the primary entrypoint when exporting a model to the Samsung
Exynos backend. The partitioner is responsible for determining which parts of the model
should be lowered to the backend and also provides an interface for configuring the
behaviour of the backend.

Currently, the configuration options for `EnnPartitioner` can be generated automatically
using the `gen_samsung_backend_compile_spec` API. For instance,

```python
from executorch.backends.samsung.partition.enn_partitioner import EnnPartitioner
from executorch.backends.samsung.serialization.compile_options import (
    gen_samsung_backend_compile_spec,
)

from executorch.exir import to_edge_transform_and_lower

chipset = "E9955"  # or "E9965" for Exynos 2600
compile_specs = [gen_samsung_backend_compile_spec(chipset)]

et_program = to_edge_transform_and_lower(
    exported_program,
    partitioner=[EnnPartitioner(compile_specs)],
).to_executorch()
```

Chipset names are case-insensitive. `"E9955"` and `"E9965"` select Exynos 2500 and
Exynos 2600. `"E9945"` selects Exynos 2400 for experimental, best-effort use; it is
not qualified or supported by LiteCore SDK, and LiteCore support is not planned.
Accepting E9945 in a compile spec does not establish device compatibility. The
Samsung LLM example rejects `--genai_mode` for E9945; that mode is available only
for E9955 and E9965.

Importing `EnnPartitioner` and lowering a model require the native
`PyEnnWrapperAdaptor` and `PyGraphWrapperAdaptor` bindings and matching LiteCore
SDK libraries. The Buck `aot_sdk_unbound` target supplies only Python sources;
the consuming environment must provide these bindings. Generating and
round-tripping compile specs through the `compile_options` library does not
require native Samsung bindings.
