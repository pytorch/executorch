# ExecuTorch

## Skills
- `/setup` - Set up environment
- `/export` - Export model to .pte
- `/building` - Build runners or C++ libs
- `/profile` - Profile execution
- `/arm` - Develop, debug, or understand the Arm TOSA, VGF, and Ethos-U backends and examples (`.claude/skills/arm/SKILL.md`)
- `/cortex-m` - Build, test, or develop the Cortex-M backend
- `/binary-size` - Analyze and reduce binary size
- `/pr-review` - Review a pull request
- `/qualcomm` - Build, test, or develop the QNN (Qualcomm AI Engine Direct) backend
- `/executorch-kb` - Search tribal knowledge base (known issues, quant recipes, debugging guides)

For work under `extension/audio/`, read [extension/audio/AGENTS.md](extension/audio/AGENTS.md).

Reference docs in `.claude/`: backends, runtime-api, quantization, llm-export, faq, tokenizers
Tribal knowledge wiki in `.wiki/`: synthesized from 2,200+ GitHub issues

For error messages, SoC compatibility questions, quantization recipes, and backend-specific debugging, consult the `/executorch-kb` skill (or read `.wiki/index.md` and navigate to the relevant article). The wiki contains tribal knowledge synthesized from 2,200+ GitHub issues with source citations. For build, test, profile, setup, or general API questions, use the dedicated skills above instead — the wiki is scoped to debugging and compatibility knowledge.

## Vulkan Backend Skills

Load `/etvk-oss-dev-load` once before any work in `backends/vulkan/`.

- `/etvk-oss-dev-load` - ExecuTorch Vulkan backend (ET-VK) core reference (`.claude/skills/etvk-oss-dev-load/SKILL.md`)
- `/etvk-oss-implement-optimize-operator-kb` - Implement, test, or optimize Vulkan operators and shaders (`.claude/skills/etvk-oss-implement-optimize-operator-kb/SKILL.md`)
- `/etvk-oss-model-validate-debug-benchmark-profile` - Export, validate, benchmark, or profile models on the Vulkan backend (`.claude/skills/etvk-oss-model-validate-debug-benchmark-profile/SKILL.md`)

## Quick Reference

**Install Python package:**
```bash
./install_executorch.sh        # first time (or .bat on Windows)
pip install -e . --no-build-isolation  # subsequent installs
```

**Build C++ libraries:** see `CMakeLists.txt`; for LLM/ASR runners use `Makefile` and `CMakePresets.json`

**Run tests:** `pytest -n auto` (Python), `ctest --output-on-failure` (C++)

**Lint:** `lintrunner init && lintrunner -a`

Details: [docs/source/using-executorch-building-from-source.md](docs/source/using-executorch-building-from-source.md)

## Naming

- Use "executorch" (lowercase) or "ExecuTorch" (camel case)
- Never "ExecutorTorch"
- "ET" only when space-constrained (unofficial)

## Commits

- Only commit when explicitly asked
- No bullet lists of changes; explain review order for large PRs, or omit for small ones
- Disclose PR was authored with AI, include tool name.

## Code Style

- Minimal comments; code should be self-documenting
- Comments only for non-obvious global context
- No trivial (1-2 LOC) single-use helpers unless significantly improving readability
- Explicit state management; no dynamic `setattr`/`getattr` patterns
- Match existing style and architecture
- Assume reader knows ExecuTorch/PyTorch basics

**When uncertain: choose simpler, more concise.**
