$if DTYPE == "half":
  enable f16;
@group(0) @binding(0) var<storage, read_write> t_out: array<${"vec4<f32>" if BK == 64 else "f32"}>;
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
  has_bias: u32,
  $if SPLITK:
    k_chunk: u32,
  $else:
    _pad: u32,
}
@group(0) @binding(5) var<uniform> params: Params;

// "steel" prefill GEMM (M>1): 64x64 tile, 256 threads; K%16==0 host-guarded.
// The "steel" name + register-tiled dequant-to-shared GEMM structure are
// inspired by MLX's steel GEMM kernels (github.com/ml-explore/mlx,
// mlx/backend/metal/kernels/steel). One template, four variants:
//   DTYPE=float           f32 storage/multiply, per-nibble weight staging.
//   DTYPE=half            f16 storage/multiply, per-nibble weight staging.
//   PWDQ (half only)      packed-word dequant: load each u32 weight word ONCE,
//     unpack all 16 nibbles of a column + hoist the per-column scale to one read
//     (the per-nibble path re-reads each word ~8x). Requires K%BK==0 (steel
//     route guarantees it) and group_size%BK==0 (hoisted scale across the tile).
//   ACC=half (PWDQ only)  f16 accumulate with fma(), cast to f32 in the epilogue
//     -- LOSSY, perplexity-gated, opt-in via a runtime spec. ACC=float is f32
//     accumulate -- BIT-EXACT to the per-nibble half kernel.
//   BK=64 (PWDQ + ACC=half only) stages a full quantization group at once.
//   SPLITK (BK=16 only)   workgroup row y covers K in [y * k_chunk, (y + 1) * k_chunk) and
//     writes its partial tile to t_out[y][M][N] (no bias); a reduce pass sums the slices.
const BM: u32 = 64u; const BN: u32 = 64u; const BK: u32 = ${BK}u;
var<workgroup> As: array<${buffer_scalar_type(DTYPE)}, ${64 * BK}>;   // BM*BK
var<workgroup> Bs: array<${buffer_scalar_type(DTYPE)}, ${BK * 64}>;   // BK*BN
// 16x16 = 256 threads, bound to the 64x64 tile + 4x4 reg tile (not a knob).
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
  let nbN = (params.N + BN - 1u) / BN;
  let bx = wid.x % nbN;      // decode 2D tile id from 1D dispatch
  let by = wid.x / nbN;
  let row0 = by * BM;
  let col0 = bx * BN;
  let tid = lid.y * 16u + lid.x;
  var acc: array<array<${buffer_scalar_type(ACC)}, 4>, 4>;
  for (var m: u32 = 0u; m < 4u; m = m + 1u) {
    for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = ${"0.0h" if ACC == "half" else "0.0"}; }
  }
  // A staging coords: 256 threads load 64x16 = 1024 f32 -> 4 rows each (4 contiguous K).
  let ar = tid / 4u;          // 0..63 (row in tile)
  let ac = (tid % 4u) * 4u;   // 0,4,8,12 (K offset, 4 contiguous)
  $if not PWDQ:
    // B staging coords: 256 threads load 16x64 = 1024 dequant weights -> 4 cols each.
    let br = tid / 16u;         // 0..15 (K within BK)
    let bc = (tid % 16u) * 4u;  // 0,4,..60 (N offset, 4 contiguous)

  $if SPLITK:
    var k0: u32 = wid.y * params.k_chunk;
    let k_end = min(params.K, k0 + params.k_chunk);
  $else:
    var k0: u32 = 0u;
    let k_end = params.K;
  loop {
    if (k0 >= k_end) { break; }
    // stage activations (edge-masked on M; K is a multiple of BK for our shapes)
    let arow = row0 + ar;
    if (arow < params.M) {
      let base = arow * params.K + k0 + ac;
      // vec4<f32> coalesced load; base is 4-aligned on the steel route (K%16==0, ac/k0 multiples of 4).
      $if BK == 64:
        let av0 = t_input[(base + 0u) >> 2u];
        let av1 = t_input[(base + 16u) >> 2u];
        let av2 = t_input[(base + 32u) >> 2u];
        let av3 = t_input[(base + 48u) >> 2u];
        As[ar * BK + ac + 0u] = f16(av0.x); As[ar * BK + ac + 1u] = f16(av0.y);
        As[ar * BK + ac + 2u] = f16(av0.z); As[ar * BK + ac + 3u] = f16(av0.w);
        As[ar * BK + ac + 16u] = f16(av1.x); As[ar * BK + ac + 17u] = f16(av1.y);
        As[ar * BK + ac + 18u] = f16(av1.z); As[ar * BK + ac + 19u] = f16(av1.w);
        As[ar * BK + ac + 32u] = f16(av2.x); As[ar * BK + ac + 33u] = f16(av2.y);
        As[ar * BK + ac + 34u] = f16(av2.z); As[ar * BK + ac + 35u] = f16(av2.w);
        As[ar * BK + ac + 48u] = f16(av3.x); As[ar * BK + ac + 49u] = f16(av3.y);
        As[ar * BK + ac + 50u] = f16(av3.z); As[ar * BK + ac + 51u] = f16(av3.w);
      $else:
        let av = t_input[base >> 2u];
        As[ar * BK + ac + 0u] = ${buffer_scalar_type(DTYPE)}(av.x);
        As[ar * BK + ac + 1u] = ${buffer_scalar_type(DTYPE)}(av.y);
        As[ar * BK + ac + 2u] = ${buffer_scalar_type(DTYPE)}(av.z);
        As[ar * BK + ac + 3u] = ${buffer_scalar_type(DTYPE)}(av.w);
    } else {
      $if BK == 64:
        for (var segment: u32 = 0u; segment < 4u; segment = segment + 1u) {
          for (var ai: u32 = 0u; ai < 4u; ai = ai + 1u) {
            As[ar * BK + ac + segment * 16u + ai] = 0.0h;
          }
        }
      $else:
        As[ar * BK + ac + 0u] = ${"0.0h" if PWDQ else "0.0"}; As[ar * BK + ac + 1u] = ${"0.0h" if PWDQ else "0.0"};
        As[ar * BK + ac + 2u] = ${"0.0h" if PWDQ else "0.0"}; As[ar * BK + ac + 3u] = ${"0.0h" if PWDQ else "0.0"};
    }
    $if PWDQ:
      // Packed-word dequant: threads [0,BN) each stage one full BK-column of Bs.
      if (tid < BN) {
        let c = tid;                 // Bs column within this tile
        let n = col0 + c;            // global output column
        if (n < params.N) {
          // Scale is constant across the BK tile (group_size % BK == 0 for all real
          // group sizes; K%BK==0 on the steel route), so hoist it to one read.
          let scale_row = (k0 / params.group_size) * params.padded_N;
          let scale = f16(t_scales[scale_row + n]);
          // Column n's BK-nibble K-slice starts at this packed word.
          // K_packed multiple of 8 => base_word stays inside column n's own region.
          let base_word = n * (params.K_packed >> 2u) + (k0 >> 3u);
          $if BK == 64:
            let words = array<u32, 8>(
                t_weight[base_word + 0u], t_weight[base_word + 1u],
                t_weight[base_word + 2u], t_weight[base_word + 3u],
                t_weight[base_word + 4u], t_weight[base_word + 5u],
                t_weight[base_word + 6u], t_weight[base_word + 7u]);
            for (var br: u32 = 0u; br < BK; br = br + 1u) {
              let word = words[br >> 3u];
              let nib = (word >> ((br & 7u) * 4u)) & 0x0Fu;
              Bs[br * BN + c] = f16(i32(nib) - 8) * scale;
            }
          $else:
            let w0 = t_weight[base_word];
            let w1 = t_weight[base_word + 1u];
            for (var br: u32 = 0u; br < BK; br = br + 1u) {
              let word = select(w1, w0, br < 8u);        // word0 holds K-slice [0,8)
              let nib = (word >> ((br & 7u) * 4u)) & 0x0Fu;
              Bs[br * BN + c] = f16(i32(nib) - 8) * scale;
            }
        } else {
          for (var br: u32 = 0u; br < BK; br = br + 1u) { Bs[br * BN + c] = 0.0h; }
        }
      }
    $else:
      // stage DEQUANTIZED weights into Bs[k][n]: 4 contiguous N per thread.
      let kk = k0 + br;               // K index for this shmem row
      let scale_row = (kk / params.group_size) * params.padded_N;
      for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let n = col0 + bc + j;
        var dqv: ${buffer_scalar_type(DTYPE)} = 0.0;
        if (n < params.N) {
          let byte_idx = n * params.K_packed + (kk >> 1u);
          let word = t_weight[byte_idx >> 2u];
          let b = (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
          var nib: u32;
          if ((kk & 1u) == 0u) { nib = b & 0x0Fu; } else { nib = (b >> 4u) & 0x0Fu; }
          $if DTYPE == "half":
            dqv = f16(i32(nib) - 8) * f16(t_scales[scale_row + n]);
          $else:
            dqv = f32(i32(nib) - 8) * t_scales[scale_row + n];
        }
        Bs[br * BN + bc + j] = dqv;
      }
    workgroupBarrier();
    for (var k: u32 = 0u; k < BK; k = k + 1u) {
      var a: array<${buffer_scalar_type(DTYPE)}, 4>;
      var bvec: array<${buffer_scalar_type(DTYPE)}, 4>;
      for (var m: u32 = 0u; m < 4u; m = m + 1u) { a[m] = As[(lid.y * 4u + m) * BK + k]; }
      for (var n: u32 = 0u; n < 4u; n = n + 1u) { bvec[n] = Bs[k * BN + lid.x * 4u + n]; }
      for (var m: u32 = 0u; m < 4u; m = m + 1u) {
        $if ACC == "half":
          for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = fma(a[m], bvec[n], acc[m][n]); }
        $elif DTYPE == "half":
          for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = acc[m][n] + f32(a[m] * bvec[n]); }
        $else:
          for (var n: u32 = 0u; n < 4u; n = n + 1u) { acc[m][n] = acc[m][n] + a[m] * bvec[n]; }
      }
    }
    workgroupBarrier();
    k0 = k0 + BK;
  }
  $if BK == 64:
    for (var m: u32 = 0u; m < 4u; m = m + 1u) {
      let r = row0 + lid.y * 4u + m;
      let c0 = col0 + lid.x * 4u;
      if (r < params.M && c0 < params.N) {
        var vv = vec4<f32>(
            f32(acc[m][0]), f32(acc[m][1]), f32(acc[m][2]), f32(acc[m][3]));
        if (params.has_bias != 0u) {
          vv = vv + vec4<f32>(
              t_bias[c0], t_bias[c0 + 1u], t_bias[c0 + 2u], t_bias[c0 + 3u]);
        }
        t_out[(r * params.N + c0) >> 2u] = vv;
      }
    }
  $else:
    for (var m: u32 = 0u; m < 4u; m = m + 1u) {
      for (var n: u32 = 0u; n < 4u; n = n + 1u) {
        let r = row0 + lid.y * 4u + m;
        let c = col0 + lid.x * 4u + n;
        if (r < params.M && c < params.N) {
          $if SPLITK:
            t_out[(wid.y * params.M + r) * params.N + c] = acc[m][n];
          $else:
            var v = ${"f32(acc[m][n])" if ACC == "half" else "acc[m][n]"};
            if (params.has_bias != 0u) { v = v + t_bias[c]; }
            t_out[r * params.N + c] = v;
        }
      }
    }
}
