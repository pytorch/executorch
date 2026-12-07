// lfm3.swa_mask: out[t, j] = 0 if pos[t] - W < j <= pos[t] else -inf (causal sliding window over L cache slots).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_pos: array<i32>;

struct Params {
  T: u32,
  L: u32,
  W: u32,
  _pad: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

override wg_size: u32 = 256u;

@compute @workgroup_size(wg_size, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) ngrp: vec3<u32>) {
  let idx = gid.x + gid.y * (ngrp.x * wg_size);
  if (idx >= params.T * params.L) {
    return;
  }
  let t = idx / params.L;
  let j = i32(idx % params.L);
  let p = t_pos[t];
  let inside = j <= p && j > p - i32(params.W);
  let ninf = bitcast<f32>(params._pad | 0xff800000u);  // -inf (_pad is 0; a runtime value, not a const-expr)
  t_out[idx] = select(ninf, 0.0, inside);
}
