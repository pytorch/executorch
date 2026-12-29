// Written as u32 words: fp32 / int32 elements take the value's bits, and a
// byte-packed bool fills whole words (4 elements each).
@group(0) @binding(0) var<storage, read_write> output: array<u32>;

struct Params {
  num_words: u32,
  fill_bits: u32,
}
@group(0) @binding(1) var<uniform> params: Params;

override wg_size: u32 = 256;

@compute @workgroup_size(wg_size)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>) {
    let idx = gid.x + gid.y * (num_workgroups.x * wg_size);
    if (idx >= params.num_words) {
        return;
    }
    output[idx] = params.fill_bits;
}
