# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Writes the "_an" variants of the subgroup GEMVs: the next GEMV computes the residual post-norm
# and the next pre-norm itself (in place of a separate rms_norm_add_norm dispatch):
#   h = res + w_post * rms_norm(x)   (written to t_h by workgroup 0)
#   y = w_next * rms_norm(h)         (kept in workgroup memory as the GEMV input)
# q4gsw_gemv_sg4_an.wgsl, q4gsw_gemv_sg8_an.wgsl and q4gsw_gemv_swiglu_sg_an.wgsl.
# usage: gen_gemv_an.py <out dir>
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_gemv_sg import gen as gen_sg  # noqa: E402
from gen_gemv_swiglu import TEXT as SWIGLU_SG  # noqa: E402

out = sys.argv[1]

NOTE = """// Prologue (every workgroup, K <= 2048): h = res + w_post * rms_norm(x) and y = w_next * rms_norm(h)
// (as lfm3.rms_norm_add followed by et_vk.rms_norm), y staged in workgroup memory as the input.
// Workgroup 0 also writes h. t_norm_w holds w_post (K values) then w_next (K values).
"""

PRO = """
struct Params {
  M: u32,
  N: u32,
  K: u32,
  K_packed: u32,
  group_size: u32,
  padded_N: u32,
  eps_post: f32,
  eps_next: f32,
}

var<workgroup> ys: array<vec4<f32>, 512>;
var<workgroup> red: array<f32, 64>;

fn wg_sum(v: f32, t: u32, sg_size: u32, sg_lane: u32) -> f32 {
  let s = subgroupAdd(v);
  if (sg_lane == 0u) {
    red[t / sg_size] = s;
  }
  workgroupBarrier();
  var total: f32 = 0.0;
  for (var i: u32 = 0u; i < 256u / sg_size; i = i + 1u) {
    total = total + red[i];
  }
  workgroupBarrier();
  return total;
}

// ys holds vec4 i of the input at (i % 8) * (K / 32) + i / 8: lane c of the GEMV reads the
// 8 vec4s of its 32-element chunk c as ys[k * (K / 32) + c], so a subgroup's loads are
// consecutive (no bank conflicts).
fn swz(i: u32) -> u32 {
  return (i & 7u) * (params.K >> 5u) + (i >> 3u);
}

fn addnorm_prologue(t: u32, first: bool, sg_size: u32, sg_lane: u32) {
  let K4 = params.K >> 2u;
  var ss: f32 = 0.0;
  for (var i: u32 = t; i < K4; i = i + 256u) {
    let v = t_x[i];
    ys[swz(i)] = v;
    ss = ss + dot(v, v);
  }
  let inv_post = inverseSqrt(wg_sum(ss, t, sg_size, sg_lane) / f32(params.K) + params.eps_post);
  var ss2: f32 = 0.0;
  for (var i: u32 = t; i < K4; i = i + 256u) {
    let h = t_norm_w[i] * (ys[swz(i)] * inv_post) + t_res[i];
    ys[swz(i)] = h;
    ss2 = ss2 + dot(h, h);
    if (first) {
      t_h[i] = h;
    }
  }
  let inv_next = inverseSqrt(wg_sum(ss2, t, sg_size, sg_lane) / f32(params.K) + params.eps_next);
  for (var i: u32 = t; i < K4; i = i + 256u) {
    ys[swz(i)] = ys[swz(i)] * inv_next * t_norm_w[K4 + i];
  }
  workgroupBarrier();
}
"""


def swizzle_reads(src):
    import re

    src = re.sub(r"\n *let ib = c \* 8u;", "", src)
    src = src.replace("ys[ib]", "ys[c]")
    return re.sub(r"ys\[ib \+ (\d)u\]", r"ys[\1u * nvec + c]", src)


def strip_params(src):
    a = src.index("struct Params {")
    b = src.index("}", a) + 1
    return src[:a] + src[b:]


def sub(src, a, b, count=1):
    assert src.count(a) == count, (a, src.count(a))
    return src.replace(a, b)


# --- sg4 / sg8 ---
for rpt in (4, 8):
    s = gen_sg(rpt)
    s = sub(
        s,
        "// fixed subgroup size >= 4 (host-checked). Same bindings as the other q4gsw GEMVs.\n",
        "// fixed subgroup size >= 4 (host-checked).\n" + NOTE,
    )
    s = sub(
        s,
        """@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_scales: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> t_bias: array<f32>;
""",
        """@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> t_res: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> t_norm_w: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> t_weight: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> t_scales: array<vec4<f32>>;
""",
    )
    s = strip_params(s)
    s = sub(
        s,
        "@group(0) @binding(5) var<uniform> params: Params;\n",
        "@group(0) @binding(7) var<uniform> params: Params;\n" + PRO,
    )
    s = swizzle_reads(s.replace("t_input[", "ys["))
    s = sub(
        s,
        """      if (params.has_bias != 0u) {
        o = o + t_bias[row0 + lane];
      }
""",
        "",
    )
    s = sub(
        s,
        "  let last = params.N - 1u;\n",
        "  let last = params.N - 1u;\n  addnorm_prologue(t, wid.x == 0u, sg_size, sg_lane);\n",
    )
    open(f"{out}/q4gsw_gemv_sg{rpt}_an.wgsl", "w").write(s)

# --- swiglu ---
s = SWIGLU_SG
s = sub(
    s,
    "// K_packed == K / 2, padded_N % 4 == 0 and a fixed subgroup size >= 4 (host-checked).\n",
    "// K_packed == K / 2, padded_N % 4 == 0 and a fixed subgroup size >= 4 (host-checked).\n"
    + NOTE,
)
s = sub(
    s,
    """@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_input: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_weight1: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> t_scales1: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> t_weight3: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> t_scales3: array<vec4<f32>>;
""",
    """@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> t_x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> t_res: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> t_norm_w: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> t_weight1: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> t_scales1: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> t_weight3: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read> t_scales3: array<vec4<f32>>;
""",
)
s = strip_params(s)
s = sub(
    s,
    "@group(0) @binding(6) var<uniform> params: Params;\n",
    "@group(0) @binding(9) var<uniform> params: Params;\n" + PRO,
)
s = swizzle_reads(s.replace("t_input[", "ys["))
s = sub(
    s,
    "  let last = params.N - 1u;\n",
    "  let last = params.N - 1u;\n  addnorm_prologue(t, wid.x == 0u, sg_size, sg_lane);\n",
)
open(f"{out}/q4gsw_gemv_swiglu_sg_an.wgsl", "w").write(s)
