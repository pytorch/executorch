load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "is_xplat", "runtime")

def define_common_targets():
    # The wrapper rewrites "//executorch/..." references for xplat in deps /
    # exported_deps / visibility only, not in srcs, so spell the schema target
    # out per cell. is_xplat() reads the package context, so it can only be
    # called from inside this function, not at module scope.
    native_graph_fbs = (
        "//xplat/executorch/backends/native:native_graph.fbs" if is_xplat() else "//executorch/backends/native:native_graph.fbs"
    )

    # Compile the native graph FlatBuffer schema to a C++ header. flatc takes an
    # output directory (not a file), so use `outs` to expand ${OUT} to the dir.
    #
    # Note that --cpp-std only picks the feature level of the flatbuffer
    # *generated* accessors. flatc takes c++0x / c++11 / c++17 only -- no c++20.
    runtime.genrule(
        name = "generate_native_graph",
        srcs = [native_graph_fbs],
        outs = {"native_graph_generated.h": ["native_graph_generated.h"]},
        default_outs = ["native_graph_generated.h"],
        cmd = " ".join([
            "$(exe {})".format(runtime.external_dep_location("flatc")),
            "--cpp",
            "--cpp-std c++11",
            "--gen-mutable",
            "--scoped-enums",
            "-o ${OUT}",
            "${SRCS}",
        ]),
    )

    # Header-only library exposing the generated FlatBuffer accessors. Kept internal
    # so flatbuffers stays an implementation detail of the reader.
    runtime.cxx_library(
        name = "native_graph_schema",
        srcs = [],
        exported_headers = {
            "native_graph_generated.h": ":generate_native_graph[native_graph_generated.h]",
        },
        exported_external_deps = ["flatbuffers-api"],
        visibility = ["//executorch/backends/native/..."],
    )

    # The native runtime program reader (standalone; no ExecuTorch dependency).
    runtime.cxx_library(
        name = "runtime",
        srcs = [
            "Deserialize.cpp",
            "Program.cpp",
        ],
        exported_headers = [
            "Program.h",
        ],
        exported_deps = [
            # Program.h publicly exposes Method (build_method), so the IR is exported.
            ":method",
        ],
        deps = [
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
            ":native_graph_schema",
            "//executorch/backends/native/runtime/deserialize:checked_math",
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
            "//executorch/backends/native/runtime/deserialize:limits",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.cxx_library(
        name = "validation",
        srcs = ["Validation.cpp"],
        exported_headers = ["Validation.h"],
        exported_deps = [
            ":method",
            ":runtime",
            "//executorch/backends/native/runtime/deserialize:package",
        ],
        deps = [
            "//executorch/backends/native/runtime/deserialize:checked_math",
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
            "//executorch/backends/native/runtime/deserialize:limits",
            "//executorch/backends/native/runtime/graph:graph_utils",
        ],
        visibility = ["PUBLIC"],
    )

    # utils/ has no BUCK of its own, so the DOT renderer's target lives here.
    runtime.cxx_library(
        name = "to_dot",
        srcs = [
            "utils/ToDot.cpp",
        ],
        exported_headers = [
            "utils/ToDot.h",
        ],
        deps = [
            ":native_graph_schema",
            ":runtime",
            "//executorch/backends/native/runtime/graph:string_format",
        ],
        visibility = ["PUBLIC"],
    )

    # Reference decoding of GGUF PackedQuant codecs, for correctness
    # testing and as a temporary engine fallback; not a performance path.
    runtime.cxx_library(
        name = "reference_gguf_quant",
        srcs = [
            "utils/ReferenceGgufQuant.cpp",
        ],
        exported_headers = [
            "utils/ReferenceGgufQuant.h",
        ],
        visibility = ["//executorch/backends/native/..."],
    )

    runtime.cxx_test(
        name = "reference_gguf_quant_test",
        srcs = ["test/ReferenceGgufQuantTest.cpp"],
        deps = [
            ":reference_gguf_quant",
            # ggml's own dequantization is the oracle.
            "fbsource//third-party/llama.cpp:ggml_base",
        ],
    )

    runtime.cxx_test(
        name = "program_version_test",
        srcs = ["test/ProgramVersionTest.cpp"],
        deps = [
            ":native_graph_schema",
            ":runtime",
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
        ],
    )

    # The names a package's optional annotations.json gives, resolved per
    # method. No engine dependency, so orchestration code can use it.
    runtime.cxx_library(
        name = "annotations",
        srcs = ["Annotations.cpp"],
        exported_headers = ["Annotations.h"],
        exported_deps = [
            ":method",
            "//executorch/backends/native/runtime/deserialize:package",
        ],
        deps = [
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
            "//executorch/backends/native/runtime/deserialize:json",
            "//executorch/backends/native/runtime/deserialize:limits",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.cxx_test(
        name = "annotations_test",
        srcs = ["test/AnnotationsTest.cpp"],
        deps = [
            ":annotations",
            "//executorch/backends/native/runtime/deserialize:deserialize_error",
            "//executorch/backends/native/runtime/deserialize:limits",
            "//executorch/backends/native/runtime/deserialize:owned_bytes",
            "//executorch/backends/native/runtime/deserialize:package_test_data",
        ],
    )

    # Binds the constants a package imports to the base package that stores
    # them, resolving their names through the base's annotations.
    runtime.cxx_library(
        name = "imports",
        srcs = ["Imports.cpp"],
        exported_headers = ["Imports.h"],
        exported_deps = [
            ":runtime",
            "//executorch/backends/native/runtime/deserialize:package",
        ],
        deps = [
            ":annotations",
            ":validation",
        ],
        visibility = ["PUBLIC"],
    )

    # A named method: one top-level Graph plus its stateful signature bindings
    # (data bindings + output specs). Sits at the Program level (peer to the reader),
    # above the graph/ package.
    runtime.cxx_library(
        name = "method",
        exported_headers = [
            "Method.h",
        ],
        exported_deps = [
            "//executorch/backends/native/runtime/graph:graph",
            "//executorch/backends/native/runtime/graph:ids",
            "//executorch/backends/native/runtime/graph:value",
        ],
        visibility = ["//executorch/backends/native/..."],
    )

    # Header-only: the off-graph KV cache a method's update_and_attend calls
    # need, for the LLM runners and executors that build it.
    runtime.cxx_library(
        name = "offgraph_cache",
        exported_headers = [
            "OffGraphCache.h",
        ],
        exported_deps = [
            ":method",
            "//executorch/backends/native/runtime/deserialize:package",
            "//executorch/extension/llm/cache:kv_cache",
            "//executorch/extension/llm/runner:constants",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.cxx_library(
        name = "tensor_info",
        srcs = ["TensorInfo.cpp"],
        exported_headers = ["TensorInfo.h"],
        exported_deps = [
            "//executorch/backends/native/runtime/graph:scalar_type",
        ],
        deps = [
            "//executorch/backends/native/runtime/deserialize:checked_math",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.cxx_library(
        name = "method_meta",
        srcs = ["MethodMeta.cpp"],
        exported_headers = ["MethodMeta.h"],
        exported_deps = [
            ":method",
            ":tensor_info",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.cxx_test(
        name = "method_meta_test",
        srcs = ["test/MethodMetaTest.cpp"],
        deps = [":method_meta"],
    )

    # The graph/ printer stops at Graph, since Method sits above that package;
    # this adds the method layer on top of it.
    runtime.cxx_library(
        name = "print",
        srcs = [
            "utils/Print.cpp",
        ],
        exported_headers = [
            "utils/Print.h",
        ],
        exported_deps = [
            ":method",
            "//executorch/backends/native/runtime/graph:print",
        ],
        visibility = ["//executorch/backends/native/..."],
    )
