// lfm3.eos_done: out[0] = max(flags[1], token[0] in eos ? 1 : 0).
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_token: array<i32>;
@group(0) @binding(2) var<storage, read> t_flags: array<f32>;
@group(0) @binding(3) var<storage, read> t_eos: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  let t = f32(t_token[0]);
  var hit = 0.0;
  for (var i = 0u; i < 4u; i = i + 1u) {
    if (t_eos[i] == t) {
      hit = 1.0;
    }
  }
  t_out[0] = max(t_flags[1], hit);
}
