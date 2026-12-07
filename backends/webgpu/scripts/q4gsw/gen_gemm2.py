# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Writes q4gsw_gemm2_<BM>x128_<h|f>[_splitk].wgsl: int4 group-wise prefill GEMM, out[M, N] = x[M, K] @ dequant(W)^T.
# usage: gen_gemm2.py <out dir>
import sys

out = sys.argv[1]
BN, BK = 128, 32


def gen(BM, TM, half, splitk, TN=8):  # noqa: C901
    S = "f16" if half else "f32"
    V = f"vec4<{S}>"
    BM4, BN4 = BM // 4, BN // 4
    TY, TX = BM // TM, BN // TN
    assert TY * TX == 256
    RS, CS = BM // (TM // 4), BN // (
        TN // 4
    )  # row / column stride between a thread's 4-row / 4-column groups
    a_blocks = (BM // 4) * (BK // 4)
    b_blocks = (BN // 4) * (BK // 8)
    L = []
    w = L.append
    if half:
        w("enable f16;")
    w(
        f"""// int4 group-wise linear for prefill (M > 1): out[M, N] = x[M, K] @ dequant(W)^T, one {BM}x{BN} output
// tile per 256-invocation workgroup with a {TM}x{TN} register tile per invocation (rows ty * 4 + 0..3{
    f' and {RS} + ty * 4 + 0..3' if TM == 8 else ''}, columns tx * 4 + 0..3{f' and {CS} + tx * 4 + 0..3' if TN == 8 else ''}).
// K advances in steps of {BK}: activations ({'converted to f16, ' if half else ''}stored [k][m]) and dequantized weights
// (stored [k][n]) are staged in workgroup memory as whole vec4s, each written by one invocation;
// products accumulate in f32. The per-column scale is read once per step (group_size % {BK} == 0).
// Requires K % {BK} == 0, group_size % {BK} == 0, K_packed == K / 2 and N % 4 == 0 (host-checked)."""
    )
    if splitk:
        w(
            f"// Split-K: workgroup row y covers K in [y * k_chunk, (y + 1) * k_chunk) (k_chunk % {BK} == 0) and writes"
        )
        w(
            "// its partial tile to t_out[y][M][N] without bias; q4gsw_splitk_reduce sums the slices."
        )
    w(
        """@group(0) @binding(0) var<storage, read_write> t_out: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight: array<u32>;
@group(0) @binding(3) var<storage, read> t_scales: array<f32>;
@group(0) @binding(4) var<storage, read> t_bias: array<f32>;

struct Params {
  M: u32,
  N: u32,
  K: u32,
  K_packed: u32,
  group_size: u32,
  padded_N: u32,
  has_bias: u32,"""
    )
    w("  k_chunk: u32," if splitk else "  _pad: u32,")
    w(
        """}
@group(0) @binding(5) var<uniform> params: Params;
"""
    )
    w(f"const BM: u32 = {BM}u;\nconst BN: u32 = {BN}u;\nconst BK: u32 = {BK}u;")
    w(f"var<workgroup> As: array<{V}, {BK * BM4}>; // [k][m / 4]")
    w(f"var<workgroup> Bs: array<{V}, {BK * BN4}>; // [k][n / 4]")
    w(
        """
fn load_x(row: u32, k: u32) -> vec4<f32> {
  if (row >= params.M) {
    return vec4<f32>(0.0);
  }
  return t_input[(row * params.K + k) >> 2u];
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let tx = t % @TX@u;
  let ty = t / @TX@u;
  let nbN = (params.N + BN - 1u) / BN;
  let row0 = (wid.x / nbN) * BM;
  let col0 = (wid.x % nbN) * BN;
  let words_per_col = params.K_packed >> 2u;"""
    )
    if splitk:
        w(
            "  var k0 = wid.y * params.k_chunk;\n  let k_end = min(params.K, k0 + params.k_chunk);"
        )
    else:
        w("  var k0 = 0u;\n  let k_end = params.K;")
    nacc = TM * (TN // 4)
    for i in range(nacc):
        w(f"  var c{i} = vec4<f32>(0.0);")
    w("  loop {\n    if (k0 >= k_end) { break; }")
    w(f"    for (var blk = t; blk < {a_blocks + b_blocks}u; blk = blk + 256u) {{")
    w(f"      if (blk < {a_blocks}u) {{")
    w("        // 4 rows x 4 k of the activations -> 4 vec4s of As (one per k).")
    w(f"        let r4 = blk % {BM4}u;\n        let kq = (blk / {BM4}u) * 4u;")
    for i in range(4):
        w(f"        let x{i} = load_x(row0 + r4 * 4u + {i}u, k0 + kq);")
    for j, comp in enumerate("xyzw"):
        w(
            f"        As[(kq + {j}u) * {BM4}u + r4] = {V}({S}(x0.{comp}), {S}(x1.{comp}), {S}(x2.{comp}), {S}(x3.{comp}));"
        )
    w("      } else {")
    w(
        "        // 4 columns x 8 k of the weights (one packed word per column) -> 8 vec4s of Bs."
    )
    w(
        f"        let b = blk - {a_blocks}u;\n        let cb = b % {BN4}u;\n        let kw = b / {BN4}u;"
    )
    w("        let nb = col0 + cb * 4u;")
    w("        let srow = (k0 / params.group_size) * params.padded_N;")
    for i in range(4):
        w(f"        let nc{i} = min(nb + {i}u, params.N - 1u);")
        w(f"        let w{i} = t_weight[nc{i} * words_per_col + (k0 >> 3u) + kw];")
        w(
            f"        let s{i} = select(0.0, t_scales[srow + nc{i}], nb + {i}u < params.N);"
        )
    for j in range(8):
        sh = j * 4
        parts = ", ".join(
            f"{S}(f32(i32((w{i} >> {sh}u) & 0xFu) - 8) * s{i})" for i in range(4)
        )
        w(f"        Bs[(kw * 8u + {j}u) * {BN4}u + cb] = {V}({parts});")
    w("      }\n    }\n    workgroupBarrier();")
    w("    for (var k = 0u; k < BK; k = k + 1u) {")
    for ai in range(TM // 4):
        off = f"{ai * RS // 4}u + " if ai else ""
        w(f"      let a{ai} = vec4<f32>(As[k * {BM4}u + {off}ty]);")
    for bi in range(TN // 4):
        off = f"{bi * CS // 4}u + " if bi else ""
        w(f"      let b{bi} = vec4<f32>(Bs[k * {BN4}u + {off}tx]);")
    comps = "xyzw"
    NB = TN // 4
    for i in range(TM):
        a = f"a{i // 4}.{comps[i % 4]}"
        for h in range(NB):
            w(f"      c{NB * i + h} = fma(vec4<f32>({a}), b{h}, c{NB * i + h});")
    w("    }\n    workgroupBarrier();\n    k0 = k0 + BK;\n  }")
    w("  let N4 = params.N >> 2u;")
    for i in range(TM):
        w(f"  {{\n    let r = row0 + {(i // 4) * RS}u + ty * 4u + {i % 4}u;")
        w("    if (r < params.M) {")
        for h in range(NB):
            col = f"col0 + {h * CS}u + tx * 4u"
            w(f"      let n{h} = {col};")
            w(f"      if (n{h} < params.N) {{")
            if splitk:
                w(
                    f"        t_out[(wid.y * params.M + r) * N4 + (n{h} >> 2u)] = c{NB * i + h};"
                )
            else:
                w(f"        var v = c{NB * i + h};")
                w("        if (params.has_bias != 0u) {")
                w(
                    f"          v = v + vec4<f32>(t_bias[n{h}], t_bias[n{h} + 1u], t_bias[n{h} + 2u], t_bias[n{h} + 3u]);"
                )
                w("        }")
                w(f"        t_out[r * N4 + (n{h} >> 2u)] = v;")
            w("      }")
        w("    }\n  }")
    w("}")
    name = f"q4gsw_gemm2_{BM}x{BN}_{'h' if half else 'f'}{'_splitk' if splitk else ''}"
    open(f"{out}/{name}.wgsl", "w").write("\n".join(L).replace("@TX@", str(TX)) + "\n")
    return name


names = []
# 32x128 serves the short-M route only, which always runs split-K.
for BM, TM, TN, half in [
    (64, 4, 8, True),
    (128, 8, 8, True),
    (64, 4, 8, False),
    (128, 8, 8, False),
    (32, 4, 4, True),
    (32, 4, 4, False),
]:
    for sk in (True,) if BM == 32 else (False, True):
        names.append(gen(BM, TM, half, sk, TN))
print("\n".join(names))
