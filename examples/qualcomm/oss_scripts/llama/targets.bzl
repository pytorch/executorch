load(
    "@fbsource//tools/build_defs:default_platform_defs.bzl",
    "ANDROID",
)
load("@fbsource//xplat/executorch/build:runtime_wrapper.bzl", "get_oss_build_kwargs", "runtime")
load("@fbsource//xplat/executorch/backends/qualcomm/third-party:third_party_libs.bzl", "qnn_third_party_dep")
load("@fbsource//xplat/executorch/backends/qualcomm/qnn_version.bzl", "get_qnn_library_version")
load("@fbcode_macros//build_defs:python_binary.bzl", "python_binary")

def define_common_targets(is_fbcode = False):
    runtime.cxx_library(
        name = "multimodal_prompt",
        exported_headers = [
            "runner/multimodal_runner/audio_chat_template.h",
            "runner/multimodal_runner/chat_template.h",
            "runner/multimodal_runner/model_version.h",
            "runner/multimodal_runner/vision_chat_template.h",
        ],
        exported_deps = [
            "//executorch/extension/llm/runner:multimodal_input",
            "//executorch/runtime/platform:platform",
        ],
        visibility = ["//executorch/examples/qualcomm/oss_scripts/lfm3/tests:"],
    )
    if not is_fbcode:
        # `runner_lib` links the upstream QNN backend. `runner_lib_no_backend`
        # leaves `QnnBackend` and the `QnnExecuTorch*CustomMem` functions to the
        # binary, so another QNN runtime (e.g. BoltNN) can run the same runner.
        for suffix, backend_deps in (
            ("", ["//executorch/backends/qualcomm/runtime:runtime"]),
            ("_no_backend", ["//executorch/backends/qualcomm/runtime:qnn_executorch_api"]),
        ):
            runtime.cxx_library(
                name = "runner_lib" + suffix,
                srcs = glob(
                    [
                        "runner/*.cpp",
                    ],
                ),
                exported_headers = glob([
                    "runner/*.h",
                ]),
                compiler_flags = [
                    "-Wno-global-constructors",
                    "-Wunused-command-line-argument",
                ],
                deps = [
                    "//executorch/extension/llm/runner:stats",
                    "//executorch/extension/tensor:tensor",
                    "//executorch/kernels/quantized:generated_lib",
                    qnn_third_party_dep("api"),
                ],
                exported_deps = [
                    "//executorch/extension/module:module",
                    "//executorch/extension/llm/sampler:sampler",
                    "//executorch/examples/models/llama/runner:runner",
                    "//executorch/examples/models/llama/tokenizer:tiktoken",
                    "//executorch/extension/evalue_util:print_evalue",
                    "//executorch/extension/llm/runner:runner_lib",
                    "//pytorch/tokenizers:llama2c_tokenizer",
                    "//pytorch/tokenizers:hf_tokenizer",
                    "//pytorch/tokenizers:regex_lookahead",
                    "//pytorch/tokenizers:tiktoken",
                ] + backend_deps,
                external_deps = [
                    "gflags",
                ],
                platforms = [ANDROID],
                **get_oss_build_kwargs()
            )

        # `qnn_llama_runner`'s CLI with its entry point renamed to
        # `qnn_llama_runner_main`, for a binary that sets up its own QNN runtime
        # before handing over.
        runtime.cxx_library(
            name = "qnn_llama_runner_main_no_backend",
            srcs = [
                "qnn_llama_runner.cpp",
            ],
            compiler_flags = [
                "-Wno-global-constructors",
            ],
            preprocessor_flags = [
                "-Dmain=qnn_llama_runner_main",
            ],
            exported_deps = [
                ":runner_lib_no_backend",
                "//executorch/extension/threadpool:threadpool",
            ],
            external_deps = [
                "gflags",
            ],
            platforms = [ANDROID],
            visibility = ["PUBLIC"],
            **get_oss_build_kwargs()
        )

        runtime.cxx_binary(
            name = "qnn_llama_runner",
            srcs = [
                "qnn_llama_runner.cpp",
            ],
            compiler_flags = [
                "-Wno-global-constructors",
            ],
            deps = [
                ":runner_lib",
                "//executorch/extension/threadpool:threadpool", # this depeneency shouldn't be needed. But it fails to build..
            ],
            external_deps = [
                "gflags",
            ],
            platforms = [ANDROID],
            **get_oss_build_kwargs()
        )

        # `qnn_llama_runner`'s CLI with its entry point renamed to
        # `qnn_llama_runner_main`, for a binary that wraps it.
        runtime.cxx_library(
            name = "qnn_llama_runner_main",
            srcs = [
                "qnn_llama_runner.cpp",
            ],
            compiler_flags = [
                "-Wno-global-constructors",
            ],
            preprocessor_flags = [
                "-Dmain=qnn_llama_runner_main",
            ],
            exported_deps = [
                ":runner_lib",
                "//executorch/extension/threadpool:threadpool",
            ],
            external_deps = [
                "gflags",
            ],
            platforms = [ANDROID],
            visibility = ["PUBLIC"],
            **get_oss_build_kwargs()
        )

        runtime.cxx_library(
            name = "multimodal_runner_lib",
            srcs = glob(["runner/multimodal_runner/*.cpp"]),
            exported_headers = glob(
                ["runner/multimodal_runner/*.h"],
                exclude = [
                    "runner/multimodal_runner/audio_chat_template.h",
                    "runner/multimodal_runner/chat_template.h",
                    "runner/multimodal_runner/model_version.h",
                    "runner/multimodal_runner/vision_chat_template.h",
                ],
            ),
            exported_deps = [
                ":multimodal_prompt",
                ":runner_lib",
                "//executorch/examples/qualcomm/oss_scripts/lfm3:speech_policy_cpp",
            ],
            compiler_flags = ["-Wno-global-constructors"],
            platforms = [ANDROID],
        )

        runtime.cxx_binary(
            name = "qnn_multimodal_runner",
            srcs = ["qnn_multimodal_runner.cpp"],
            compiler_flags = ["-Wno-global-constructors"],
            deps = [
                ":multimodal_runner_lib",
                "//executorch/extension/threadpool:threadpool",
            ],
            external_deps = ["gflags"],
            platforms = [ANDROID],
            **get_oss_build_kwargs()
        )

    else:
        runtime.python_library(
            name = "static_llama",
            srcs = [
                "model/__init__.py",
                "model/apply_rope.py",
                "model/audio_encoder.py",
                "model/embedding.py",
                "model/feed_forward.py",
                "model/layernorm.py",
                "model/static_llama.py",
                "model/vision_encoder.py",
            ],
            deps = [
                ":masking_utils",
                "//caffe2:torch",
                "//executorch/examples/qualcomm:utils",
                "//executorch/examples/models/llama:transformer_modules",
                "fbsource//third-party/pypi/transformers:transformers",
            ],
        )

        runtime.python_library(
            name = "masking_utils",
            srcs = [
                "masking_utils.py",
            ],
            deps = [
                "//caffe2:torch",
            ],
        )

        runtime.python_library(
            name = "decoder_constants",
            srcs = [
                "decoder_constants.py",
            ],
        )

        runtime.python_library(
            name = "encoder",
            srcs = [
                "encoder/__init__.py",
                "encoder/encoder_config.py",
                "encoder/encoder_quant_recipe.py",
            ],
            deps = [
                ":static_llama",
                "//caffe2:torch",
                "//executorch/examples/qualcomm/oss_scripts/lfm3:lfm3",
            ],
        )

        runtime.python_library(
            name = "static_llm_quant_recipe",
            srcs = [
                "static_llm_quant_recipe.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/qualcomm/quantizer:quantizer",
                "//pytorch/ao:torchao",
            ],
        )

        runtime.python_library(
            name = "tokenizer",
            srcs = [
                "tokenizer.py",
            ],
            deps = [
                ":decoder_constants",
                ":static_llama",
                "//caffe2:torch",
                "fbsource//third-party/pypi/transformers:transformers",
            ],
        )

        runtime.python_library(
            name = "utils",
            srcs = [
                "utils.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/exir:lib",
            ],
        )

        runtime.python_library(
            name = "inference",
            srcs = [
                "inference/__init__.py",
                "inference/decoder.py",
                "inference/encoder.py",
                "inference/model.py",
            ],
            deps = [
                ":masking_utils",
                "//caffe2:torch",
            ],
        )

        runtime.python_library(
            name = "dataset",
            srcs = [
                "dataset/__init__.py",
                "dataset/builders.py",
                "dataset/collators.py",
                "dataset/config.py",
                "dataset/constants.py",
                "dataset/datasets.py",
                "dataset/loaders.py",
                "dataset/preprocessors.py",
                "dataset/schema.py",
                "dataset/targets.py",
            ],
            deps = [
                ":decoder_constants",
                ":encoder",
                ":masking_utils",
                ":tokenizer",
                "//caffe2:torch",
                "//executorch/examples/models/llama:eval_library",
                "fbsource//third-party/pypi/lm-eval:lm-eval",
                "fbsource//third-party/pypi/transformers:transformers",
            ],
        )

        runtime.python_library(
            name = "quantize",
            srcs = [
                "quantize/__init__.py",
                "quantize/ptq.py",
                "quantize/qat.py",
                "quantize/strategy.py",
            ],
            deps = [
                ":decoder_constants",
                ":inference",
                ":train",
                ":utils",
                "//caffe2:torch",
                "//executorch/backends/qualcomm/_passes:passes",
            ],
        )

        runtime.python_library(
            name = "train",
            srcs = [
                "train/__init__.py",
                "train/config/__init__.py",
                "train/config/config.py",
                "train/loss.py",
                "train/trainer.py",
                "train/utils.py",
            ],
            resources = [
                "train/config/lr_config.yaml",
                "train/config/qad.yaml",
            ],
            deps = [
                ":dataset",
                "//caffe2:torch",
                "fbsource//third-party/pypi/pyyaml:pyyaml",
                "fbsource//third-party/pypi/tqdm:tqdm",
            ],
        )

        runtime.python_library(
            name = "mix_precision_analyzer",
            srcs = [
                "mix_precision_analyzer.py",
            ],
            deps = [
                ":inference",
                "//caffe2:torch",
                "//executorch/backends/qualcomm/quantizer:quantizer",
                "//executorch/devtools:lib",
                "//executorch/exir:lib",
                "//pytorch/ao:torchao",
            ],
        )

        runtime.python_library(
            name = "evaluator",
            srcs = [
                "evaluator/__init__.py",
                "evaluator/device_evaluator.py",
                "evaluator/lm_eval_adapter.py",
            ],
            deps = [
                ":dataset",
                ":decoder_constants",
                ":inference",
                ":tokenizer",
                ":utils",
                "//caffe2:torch",
                "//executorch/backends/qualcomm:export_utils",
                "//executorch/examples/models/llama:eval_library",
                "//pytorch/ao:torchao",
                "fbsource//third-party/pypi/lm-eval:lm-eval",
            ],
        )

        runtime.python_library(
            name = "wrappers",
            srcs = [
                "wrappers/__init__.py",
                "wrappers/attention_sink_wrappers.py",
                "wrappers/base_component.py",
                "wrappers/llm_wrappers.py",
            ],
            deps = [
                ":dataset",
                ":decoder_constants",
                ":encoder",
                ":evaluator",
                ":inference",
                ":mix_precision_analyzer",
                ":model_registry",
                ":quantize",
                ":static_llama",
                ":static_llm_quant_recipe",
                ":tokenizer",
                "//caffe2:torch",
                "//executorch/backends/qualcomm:export_utils",
                "//executorch/backends/qualcomm/_passes:passes",
                "//executorch/backends/qualcomm/quantizer:quantizer",
                "//executorch/backends/qualcomm/utils:utils",
                "//executorch/devtools/backend_debug:delegation_info",
                "//executorch/examples/models/llama:hf_download",
                "//executorch/examples/models/llama:source_transformation",
                "//executorch/examples/models/lfm3:lfm3",
                "//executorch/extension/llm/custom_ops:model_sharding_py",
                "//pytorch/ao:torchao",
                "fbsource//third-party/pypi/transformers:transformers",
            ],
        )

        runtime.python_library(
            name = "model_registry",
            srcs = ["__init__.py"],
            deps = [
                ":decoder_constants",
                ":encoder",
                ":static_llama",
                ":static_llm_quant_recipe",
                "//executorch/examples/models/codegen:codegen",
                "//executorch/examples/models/gemma:gemma",
                "//executorch/examples/models/gemma2:gemma2",
                "//executorch/examples/models/gemma3:gemma3",
                "//executorch/examples/models/gemma4:gemma4",
                "//executorch/examples/models/glm:glm",
                "//executorch/examples/models/granite:granite",
                "//executorch/examples/models/granite_speech:granite_speech",
                "//executorch/examples/models/internvl3:internvl3",
                "//executorch/examples/models/lfm3:lfm3",
                "//executorch/examples/models/phi_4_mini:phi_4_mini",
                "//executorch/examples/models/qwen2_5:qwen2_5",
                "//executorch/examples/models/qwen3:qwen3",
                "//executorch/examples/models/smollm2:smollm2",
                "//executorch/examples/models/smollm3:smollm3",
                "//executorch/examples/models/smolvlm:smolvlm",
                "fbsource//third-party/pypi/tabulate:tabulate",
            ],
        )

        runtime.python_library(
            name = "llama_lib",
            srcs = ["llama.py"],
            deps = [
                ":dataset",
                ":decoder_constants",
                ":encoder",
                ":evaluator",
                ":masking_utils",
                ":model_registry",
                ":static_llm_quant_recipe",
                ":tokenizer",
                ":wrappers",
                "//executorch/examples/models/llama:source_transformation",
                "//caffe2:torch",
                "//executorch/backends/qualcomm:export_utils",
                "//executorch/backends/qualcomm/partition:partition",
                "//executorch/backends/qualcomm/quantizer:quantizer",
                "//executorch/devtools/backend_debug:delegation_info",
                "//executorch/devtools:lib",
                "//executorch/examples/models:models",
                "//executorch/examples/models/llama:hf_download",
                "//executorch/examples/models/lfm3:lfm3",
                "//executorch/examples/qualcomm/oss_scripts/llama:range_setting_pt2e",
                "//executorch/examples/qualcomm/oss_scripts/llama:static_llama",
                "//executorch/examples/qualcomm/oss_scripts/lfm3:speech_policy",
                "//executorch/extension/export_util:export_util",
                "//executorch/extension/llm/export:export_lib",
                "//executorch/extension/pybindings:aten_lib",
            ],
        )

        runtime.python_library(
            name = "range_setting_pt2e",
            srcs = [
                "range_setting_pt2e.py",
            ],
            deps = [
                "//caffe2:torch",
                "//executorch/backends/qualcomm:export_utils",
            ],
        )

        python_binary(
            name = "llama",
            main_function = "executorch.examples.qualcomm.oss_scripts.llama.llama.main",
            preload_deps = [
                "//executorch/extension/llm/custom_ops:model_sharding_py",
            ],
            deps = [
                ":llama_lib",
            ],
        )

        runtime.command_alias(
            name = "llama_qnn",
            env = {
                "LD_LIBRARY_PATH": "$(location fbsource//third-party/qualcomm/qnn/qnn-{0}:qnn_offline_compile_libs)".format(get_qnn_library_version()),
                # Place holder to pass the QNN_SDK_ROOT check in executorch/examples/qualcomm/utils.py
                "QNN_SDK_ROOT": "",
            },
            exe = ":llama",
        )
