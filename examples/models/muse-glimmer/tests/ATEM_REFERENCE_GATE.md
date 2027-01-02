# Verify Glimmer's selective generation policy on parser fixtures

`atem_reference_gate` is a CPU fixture driver, not a decoder or a second grammar implementation. It constructs the same `atem::make_provider` that the Muse worker uses, compiles each descriptor, and forks a fresh generation. It checks each proposed token against the required mask and a draft fork before advancing the owner. Unrestricted prose is counted separately; the gate does not fabricate a mask there. Retained IDs pass through the production `TextOutput`, stream annotator and terminal proof builder. Supplied probes (including EOS/EOT for incomplete bodies) run on disposable forks.

## Build and run

From the repository root, the model policy's CMake subdirectory builds the **same `muse_glimmer_atem` target used by the batching worker** without configuring an inference backend. It requires a supported native [LLGuidance SDK](../../../../extension/llm/llguidance/README.md) and the populated tokenizer gitlink with its submodules. The default checkout paths below can be overridden with `-DEXECUTORCH_TOKENIZERS_SOURCE=...` and (for unit tests) `-DEXECUTORCH_GOOGLETEST_SOURCE=...`.

```sh
export MUSE_GLIMMER_HF_DIR=/path/to/local/glimmer_1_5
test -s "$MUSE_GLIMMER_HF_DIR/tokenizer.json" || exit 1
BUILD="$PWD/build-atem"
cmake -S examples/models/muse-glimmer/runtime/atem -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DEXECUTORCH_LLGUIDANCE_ROOT="$SDK" \
  -DEXECUTORCH_LLGUIDANCE_LIBRARY_SHA256="$TRUSTED_SHA256"
cmake --build "$BUILD" --target muse_glimmer_atem_test atem_reference_gate
GTEST_OUTPUT="xml:$BUILD/atem-unit.xml" ctest --test-dir "$BUILD" \
  -R '^muse_glimmer_atem$' --no-tests=error --output-on-failure
python3 - "$BUILD/atem-unit.xml" <<'PY'
import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall('.//testcase')
if not cases or any(c.get('result') != 'completed' or c.find('skipped') is not None for c in cases):
    raise SystemExit('ATEM native tests missing or skipped; check MUSE_GLIMMER_HF_DIR')
PY
export MUSE_GLIMMER_REFERENCE_GATE="$BUILD/atem_reference_gate"
T=examples/models/muse-glimmer/tests
bash "$T/run_atem_reference_gate.sh" et --junitxml=atem-et.xml
```

To test the installed **tokenizer** instead, configure a fresh build with `-Dtokenizers_DIR="$PREFIX/lib/cmake/tokenizers" -DCMAKE_PREFIX_PATH="$PREFIX"`. The package must be built from the matching tokenizer gitlink with `SUPPORT_REGEX_LOOKAHEAD=ON`. Keep `EXECUTORCH_TOKENIZERS_SOURCE` pointing at that source: this tokenizer exports its Unicode-category function but does not install its `unicode.h`. The target supplies that narrow include path; do not add compiler flags to the consumer to mask a missing dependency. This standalone test uses ExecuTorch source headers, not an installed full ExecuTorch runner. It needs no GPU, model weights or downloaded inference backend. `-DBUILD_TESTING=OFF` builds just the provider/reference gate, without GoogleTest.

For an ordinary Glimmer batching build (`EXECUTORCH_BUILD_LLGUIDANCE=ON`), run `cmake --build "$BUILD" --target atem_reference_gate`; under the default single-config layout, the gate is **`$GLIMMER_BINARY_DIR/atem/atem_reference_gate`**, where `GLIMMER_BINARY_DIR` is the binary directory of `examples/models/muse-glimmer`. Set `MUSE_GLIMMER_REFERENCE_GATE` to that executable before running the same launcher. The gate is excluded from the default build and is never linked into the server.

`et` runs the original `test_atem_tool_parser.py` assertions, the generation-policy fixtures, and the token-identity/prefill controls. On selected original parser tests the pytest plugin captures inputs, leaves the parser unchanged, and checks the observations *after* its assertions. Other parser-only cases are not claimed as native coverage. The Python harness uses the local tokenizer and serving/test dependencies. The required binary and tokenizer are checked by the launcher; omit the optional native suite from an ordinary developer run only as an explicit skip.

## Frozen multi-project regression (no framework imports)

With the three immutable reference capture files available locally:

```sh
bash "$T/run_atem_reference_gate.sh" frozen /path/to/captures
```

The [stdlib replay driver](replay_atem_traces.py) verifies each capture's fixed SHA-256, number and order of observations, then feeds the original token IDs, declared names and verified prefill to the same native executable. Per observation it compares **every** proposal bit, forked stop probes, first rejection, mask vs. unrestricted counts, termination, and exact published header/body ranges. It fails on extra/missing rows or an input digest mismatch. It does not load a framework, install software, load weights, compare unrestricted prose against a constrained-prose grammar, or report an upstream pytest pass from replay. No decoded prompt/output or capture is bundled into the product.

| Capture file | Origin | Observations |
|---|---|---:|
| `et.native.jsonl` | ExecuTorch original tool parser and supplemental controls, `045097471ed4ea5fca587f36a2346a6e1446605c` | 48 |
| `vllm.native.jsonl` | Original Glimmer parser/parse-delta fixtures, `04eaaa35cab637a65c5d659ab188c4c0a61fe6c7` | 29 |
| `sglang.native.jsonl` | Original Glimmer detector/format inputs, `e7b429b2fbb9f8073becee18d9bcc3ac04f8946f` | 19 |

The oracle contains a prior native result for each fixture; the test does not regenerate its own expected values. Acceptance/termination here describes those 96 sequences, not equivalence of whole languages, model-generated-token parity, or execution of the upstream frameworks. The current policy intentionally permits prose-only endings and keeps protected header spellings literal. The counterexample is actionable: the test must assert *no committed tool span* in such cases, not require rejection of otherwise valid prose.
