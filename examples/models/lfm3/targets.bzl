load("@fbcode_macros//build_defs:python_unittest.bzl", "python_unittest")
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "runtime")

def define_common_targets(is_fbcode = False):
    if not is_fbcode:
        return

    runtime.python_library(
        name = "lfm3",
        srcs = [
            "__init__.py",
            "convert_weights.py",
        ],
        _is_external_target = True,
        base_module = "executorch.examples.models.lfm3",
        resources = {
            "config/1_7b_config.json": "config/1_7b_config.json",
        },
        deps = [
            "//caffe2:torch",
            "//executorch/examples/models:checkpoint",
            "fbsource//third-party/pypi/safetensors:safetensors",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.python_library(
        name = "prepare_mlx_checkpoint_lib",
        srcs = ["prepare_mlx_checkpoint.py"],
        _is_external_target = True,
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":lfm3",
            "//caffe2:torch",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
            "//executorch/extension/llm/export:export_lib",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.python_binary(
        name = "prepare_mlx_checkpoint",
        main_function = "executorch.examples.models.lfm3.prepare_mlx_checkpoint.main",
        deps = [":prepare_mlx_checkpoint_lib"],
    )

    runtime.python_library(
        name = "test_utils",
        srcs = ["test_utils.py"],
        _is_external_target = True,
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":lfm3",
            "//caffe2:torch",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
        ],
        visibility = ["PUBLIC"],
    )

    python_unittest(
        name = "test_lfm3",
        srcs = ["test_lfm3.py"],
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":lfm3",
            ":prepare_mlx_checkpoint_lib",
            ":test_utils",
            "//executorch/examples/models/llama:export_library",
            "//caffe2:torch",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
            "//executorch/extension/llm/export:export_lib",
        ],
    )

    runtime.python_library(
        name = "dflash2",
        srcs = [
            "dflash2/__init__.py",
            "dflash2/build_draft_vocab.py",
            "dflash2/convert_draft.py",
            "dflash2/decode.py",
            "dflash2/proposer.py",
            "dflash2/speculate.py",
            "dflash2/target.py",
        ],
        _is_external_target = True,
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":lfm3",
            "//caffe2:torch",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
            "//executorch/examples/models/lfm2:lfm2",
            "//executorch/examples/models/muse-glimmer/model:dflash_model",
            "fbsource//third-party/pypi/safetensors:safetensors",
        ],
        visibility = ["PUBLIC"],
    )

    runtime.python_library(
        name = "dflash2_tree",
        srcs = ["dflash2/tree.py"],
        _is_external_target = True,
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":dflash2",
            "//caffe2:torch",
            "//executorch/backends/mlx:llm_attention",
        ],
        visibility = ["PUBLIC"],
    )

    python_unittest(
        name = "test_dflash2_tree",
        srcs = [
            "dflash2/test_dflash2.py",
            "dflash2/test_tree.py",
        ],
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":dflash2",
            ":dflash2_tree",
            ":lfm3",
            ":test_utils",
            "//caffe2:torch",
            "//executorch/backends/mlx:llm_attention",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
            "//executorch/examples/models/muse-glimmer/model:dflash_model",
        ],
    )

    python_unittest(
        name = "test_dflash2",
        srcs = ["dflash2/test_dflash2.py"],
        base_module = "executorch.examples.models.lfm3",
        deps = [
            ":dflash2",
            ":lfm3",
            ":test_utils",
            "//caffe2:torch",
            "//executorch/examples/models/llama:llama_transformer",
            "//executorch/examples/models/llama:transformer_modules",
            "//executorch/examples/models/muse-glimmer/model:dflash_model",
        ],
    )
