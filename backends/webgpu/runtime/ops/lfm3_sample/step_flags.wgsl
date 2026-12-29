// lfm3.step_flags: out = [keep, freeze, 0, 0]; keep = pos[0] > 0, freeze = samp[6] > 0.5 ? 0 : done[0].
@group(0) @binding(0) var<storage, read_write> t_out: array<f32>;
@group(0) @binding(1) var<storage, read> t_pos: array<i32>;
@group(0) @binding(2) var<storage, read> t_done: array<f32>;
@group(0) @binding(3) var<storage, read> t_samp: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
  t_out[0] = select(0.0, 1.0, t_pos[0] > 0);
  t_out[1] = select(t_done[0], 0.0, t_samp[6] > 0.5);
  t_out[2] = 0.0;
  t_out[3] = 0.0;
}
