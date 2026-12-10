# Experiment Procedure

Standard procedure for testing an experimental optimization with
`etvk_ops_bench`.

## Rules

1. While testing an experiment, do not edit production shaders, modules, or
   pickers. Check on every build that all pre-existing SPIR-V modules are
   byte-identical to the parent build.
2. Experiments modify copies of production code, exposed as `etvk_ops_bench`
   routes.
3. Production and experiment run as arms of one process. Never select variants
   with specialization constants, environment variables, or CLI flags: they
   force separate processes, and a selector constant changes the "off" path's
   ISA (an unmodified hook control ran 6–12% slower on one Adreno generation).
4. A win counts only after it is ported into the production path and confirmed
   parent binary vs commit binary (A/B protocol in the `etvk-oss-dev-load` skill).

## Performance Model

```
Compute Shader Dispatch latency = f(shader code and specialization constants, LWG, GWG, storage/layout/shape/dtype of every binding)

```

Depending on what an experiment changes, attempt to screen the impact of the
change cheaply before executing a full validation.

| Change                                                   | Cheapest valid screen                                  |
| -------------------------------------------------------- | ------------------------------------------------------ |
| Shader body, same bindings and layouts                   | Shader benchmark, `shader_sweep`                       |
| LWG or GWG for a fixed shader                            | Shader benchmark, `lwg_size_sweep` or explicit vectors |
| Picker logic (tile, LWG, GWG, variant selection)         | Shader benchmark per shape, then picker as a route     |
| Storage, layout, prepacking, added or removed dispatches | Operator benchmark, `route_sweep`                      |

## Carbon Copies

- **Shader:** new codegen variant or template with an experiment suffix (e.g.
  `_ui`), compiled to its own module.
- **C++:** copy the impl entry point or picker under a new name; production
  callers never reach it.
- **Route:** register under the production operator:

  ```cpp
  REGISTER_OPERATOR_ROUTES {
    REGISTER_OPERATOR_ROUTE(aten.linear.default, exp_unchecked, build_linear_exp_unchecked);
  }
  ```

  The builder rejects unknown options, throws `UnsupportedRoute` for uncovered
  shapes, and never falls back. Varied knobs (tile, LWG, storage, policy) are
  route options. A picker experiment is a builder that calls the production
  entry point with the experimental policy; `auto` stays untouched. Add a route
  library first if the operator has none.

## Same-Process Comparison

Cases run sequentially, so device state may drift within a process (5–8%
slot-position bias on one phone; Adreno 8xx heats within 10–20 s).

- **Reference first and last:** `"route_sweep": ["auto", X, X, "auto"]` (routes
  expand innermost, so arms stay adjacent per shape) or
  `"shader_sweep": [prod, exp, exp, prod]`.
- **Short processes:** about 10 cases and 15–20 s at most, each gated per
  "Benchmarking on Android Devices" in the `etvk-oss-dev-load` skill. Repeat processes for
  more samples.
- **Clocks:** slight drift between arms is fine. Rerun only when an arm's
  `*_observed_gpu_clock_freq_MHz` falls well below the others (thermal cap or
  under-ramp).
- **Dispatch check before timing:** double check that the dispatched shader,
  GWG, and LWG for each arm is expected. Use `execute_nodes` /
  `shader_breakdown` or resolved `gwg_size` / `lwg_size`.
- **Correctness:** leave validation on; an experiment is not valid if it
  produces incorrect results.

## Shader Benchmark Guidelines

- **Interface matches production:** binding order, `meta_ubo` entries, push
  constants, specialization constants (IDs 3+) must match the production
  dispatch.
- **Reference required:** `REGISTER_SHADER_REFERENCE` or a compatible one;
  otherwise a wrong-answer kernel looks fast. Add one if none exists.
