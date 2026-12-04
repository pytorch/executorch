# The ExecuTorch Vulkan Backend

Please see the [Vulkan Backend Overview](../../docs/source/backends/vulkan/vulkan-overview.md)
to learn more about the ExecuTorch Vulkan Backend.

## Developing with AI Coding Agents

The repo ships skills for developing ET-VK with Claude Code (or any agent that
reads `.claude/skills/`):

| Skill | Covers |
|---|---|
| [`etvk-oss-dev-load`](../../.claude/skills/etvk-oss-dev-load/SKILL.md) | Core reference: source map, data flow, CI, and rules for benchmarking on Android GPUs. Load once before ET-VK work. |
| [`etvk-oss-implement-optimize-operator-kb`](../../.claude/skills/etvk-oss-implement-optimize-operator-kb/SKILL.md) | Implementing, testing, and optimizing operators: GLSL shaders, YAML codegen, C++ dispatch, storage and layouts, `etvk_ops_bench`, and GPU profiling. |
| [`etvk-oss-model-validate-debug-benchmark-profile`](../../.claude/skills/etvk-oss-model-validate-debug-benchmark-profile/SKILL.md) | Exporting models, validating outputs, benchmarking latency, profiling per-op timing, and debugging wrong outputs. |

Start each session with `/etvk-oss-dev-load`. Then describe the goal in plain
language, naming a skill if needed:

| Task | Example prompt |
|---|---|
| Fix wrong output | "Validate `<model>.pte` against the eager reference on `<device>`, find the operator that produces wrong output, and fix it with a regression test." |
| Add an operator | "Use `etvk-oss-implement-optimize-operator-kb` to implement `<operator>` in ET-VK, register it in the op registry, and add correctness coverage that runs in CI." |
| Optimize an operator | "Optimize `<operator>` for these shapes on `<device>`. Validate correctness first, then compare the parent and candidate builds with A-B-B-A runs, and report GPU clocks and thermal state." |
| Enable a new model | "Export `<model>` to Vulkan, report CPU fallbacks, validate the output, and benchmark it on `<device>`." |

### Tips for optimization work

- **Test on a diverse range of GPUs.** Performance differs across GPU brands
  (Adreno, Mali, Xclipse, PowerVR) and across generations within a brand.
- **Watch for gating that is too narrow.** Agents tend to restrict an
  optimization to the devices they validated on, e.g. gating a new code path on
  Adreno because they only tested Adreno GPUs.
  - Many optimizations, such as tiling or reducing the work in a shader, don't
    depend on the GPU architecture at all.
  - Make gating as broad as possible: a GPU family or generation rather than
    specific GPU names, and categories of shapes (e.g. reduction dim above or
    below a threshold) rather than specific input shapes.
- **Optimize on one device first, then generalize.** Device access is the main
  bottleneck. Have the agent focus on one device (or a small group) until the
  result is acceptable, then test on other devices and generalize.
- **Keep devices cool.** Phones heat up during experiments, which throttles
  clocks and slows iteration. A fan or a cold drink against the phone helps.

### Review before submitting a PR

Before opening a PR, check out your top commit and ask your agent for an
independent review:

```
For the commits on this branch (double check which commit is checked out):

Spawn an independent reviewer subagent to perform an adversarial review of the
changes. In addition to general code review guidance, instruct the reviewer to
consider:

- How could the changes break, or be broken?
- Could other parts of the codebase break because of the changes?
- How can the code be structured to be easier to maintain? Can existing code be
  shared or reused? Can new code be written more compactly?
- Is there sufficient test coverage for the changes? Can the changes be proven
  to be correct?
- Are ET-VK best practices (such as those in the
  etvk-oss-implement-optimize-operator-kb skill) followed?

For each commit, the reviewer should report a recommendation ("Land as-is" or
"Requires Changes"), headline results, and findings, each tagged with a
severity and a short identifier (e.g. A1) and a proposed fix.

The reviewer may write and run ad-hoc tests or code changes to stress test the
code, and try potential fixes, but must not commit or amend any code.

When the findings are in, evaluate each one and fix those with merit, keeping
any performance or functionality improvements intact.
```

Once the automated review completes, skim the changes yourself. Common things
to look out for:

- C++ dispatch code
  - Check that gating logic isn't too narrow, such as an optimization limited
    to one GPU family or to specific input shapes (see
    [Tips for optimization work](#tips-for-optimization-work)).
  - Reuse existing abstractions (classes, functions) wherever possible.
- GLSL / YAML shader code
  - Extend an existing shader template with extra YAML entries rather than
    adding a new, slightly different template.
  - Prefer a specialization constant over a new shader variant to control a
    branch. Extra variants increase binary size.
