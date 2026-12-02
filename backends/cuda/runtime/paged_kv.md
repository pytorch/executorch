# Paged off-graph KV: graph contract

The `paged` off-graph KV layout keeps the batched-sequence step (`seq_cols`,
`seq_info`, one fused `sdpa_varlen` per layer) and replaces "one column per
sequence" with pages of a shared pool per window group. This file is the
contract between the lowering (`backends/cuda/passes/lower_offgraph_kv.py`,
`backends/cuda/triton/kernels/sdpa_varlen.py`) and the runtime cache that
serves the program, whose page bookkeeping is the neutral `PagedCache`
(`extension/llm/cache/paged_cache.{h,cpp}`). Both sides implement every
formula below; keep them in step.

## Export

The lowering manifest (compile spec `offgraph_kv_manifest`, JSON) carries:

| key | meaning |
| --- | --- |
| `layout` | `"paged"` |
| `maximum_capacity`, `max_write`, `layers` | as for every layout |
| `max_seqs`, `max_segments` | as batched-sequence; `max_segments == 2 * max_seqs` |
| `causal` | as batched-sequence; `context_window` and `symmetric_window` (DFlash draft attention) are refused |
| `page_size` | 64 (tokens per page; fixed) |
| `page_table_cols_global` | `Pg = ceil(maximum_capacity / 64)`; present iff a flat layer exists |
| `max_pages_global` | declared global pool extent in pages, scratch page included; default `max_seqs * Pg + 1`; any value >= 2 (a smaller pool is overcommitted and refuses steps at its extent) |
| `ring_window` | the one sliding window `W` of every ring layer; present iff a ring layer exists |
| `page_table_cols_ring` | `Pr = ceil((W + max_write - 1) / 64) + 1` |
| `rollback_margin` | `R`, ring positions kept below the window for rewinds and clones; default 64 (one page); present iff a ring layer exists |
| `max_pages_ring` | declared ring pool extent in pages, scratch page included; at least and by default `max_seqs * (Pr + ceil(R / 64)) + 1` |

The export writes every derived field; the lowering rejects a manifest whose
stated table widths disagree with these formulas, a negative or non-integer
`rollback_margin`, a `max_pages_ring` below the minimum for its margin, a pool
whose rows (`max_pages * 64`) or a table whose entries do not fit int32, or a
group field without a layer of that group. The exporter also publishes the
same numbers as constant methods `get_offgraph_kv_<key>` (`page_size`,
`page_table_cols_global`, `page_table_cols_ring`, `max_pages_global`,
`max_pages_ring`, `ring_window`, `rollback_margin`), next to
`get_offgraph_kv_max_seqs`; the lowering itself writes none of them, and
`paged_geometry()` computes them for the exporter.

## Runtime-owned constants (fixed shapes, fixed addresses)

| FQN | dtype | shape |
| --- | --- | --- |
| `__et_offgraph_kv_layer_<id>_k`, `..._v` | bf16 | `[1, max_pages_<group> * 64, H_kv, D]` |
| `__et_offgraph_kv_seq_cols` | int64 | `[max_write]` |
| `__et_offgraph_kv_seq_info` | int32 | `[max_segments, 5]` |
| `__et_offgraph_kv_page_table_global` | int32 | `[max_seqs + 1, Pg]` (iff a flat layer exists) |
| `__et_offgraph_kv_page_table_ring` | int32 | `[max_seqs + 1, Pr]` (iff a ring layer exists) |

A layer's group is `global` for policy `flat`, `ring` for policy `ring`. Each
layer's K and V pool is viewed as `[max_pages * 64, H_kv, D]`: pool row
`page * 64 + offset`. Only the extent is declared; the runtime may back fewer
pages and grow the backing in place (VMM). Page `p` of a group indexes the
same rows in every layer of that group. Page 0 of each pool is the scratch
page: padding and out-of-step writes land there, and attention never reads it.

The program only reads `seq_cols`, `seq_info` and the page tables. Neither
attention kernel writes `seq_info` or a page table (checked with the mutation
analysis AOTI uses to decide which kernel arguments to clone), so AOTI passes
them to the kernels in place rather than cloning them per launch. The runtime
writes them before each forward. Each constant's address stays fixed for the
program's life and is at least 16-byte aligned (the compiled kernels assume
it). They may share one allocation, so the runtime can refresh them with one
host-to-device copy.

## Per step

* `seq_info[s] = (q_start, q_len, slot, kv_end, unused)` per segment, exactly
  as batched-sequence; `slot` is the sequence's row in both page tables.
  Field 4 is ignored by the paged kernels. Unused rows have `q_len == 0`.
* `seq_cols[i]` = slot of token `i`; padding tokens use slot `max_seqs`.
* `page_table_global[slot][l]` = pool page of logical page `l`
  (positions `[64 l, 64 l + 64)`).
* `page_table_ring[slot][l % Pr]` = pool page of logical page `l` (a ring of
  table entries, not of rows). Before the forward every page overlapping
  `[pos - W + 1, pos + T)` for the step's first position `pos` and its `T`
  tokens must be mapped. A step needs at most `ceil((W + T - 1) / 64) + 1 <=
  Pr` consecutive logical pages, so live entries never alias.
* Row `max_seqs` (the padding sequence) of each table is all zeros (scratch);
  so is every unmapped entry.

Write slot of token `i` (slot `s`, position `p`): pool row
`page_table[s][p // 64] * 64 + p % 64` (ring: entry `(p // 64) % Pr`; global:
a position past the row, `p // 64 >= Pg`, writes the scratch page instead).
The write is fused into the K/V producer kernels (index_copy), K-norm and RoPE
included.

Attention: `triton::sdpa_varlen(..., page_table=table, page_wrap=ring)`. Keys
are swept in logical order from the first page the query's window overlaps
(rows below the window inside that page, and rows at or past `kv_end` inside
the last page, are masked off the loads, so they may hold anything). Global
layers are bitwise identical to the batched-sequence column layout at the same
split count; ring layers sweep only the window (not the legacy
`W + max_write - 1` ring rows) and agree with it within bf16 rounding.

## Ring retention and the rollback margin

After a step, a ring sequence of length `len` releases the pages wholly below
`len - W + 1 - R` once no clone or snapshot references them. A rewind or
`seq_clone(upto)` may target any position from the sequence's retained
boundary (`PagedCache::retained_from()`) on; one to a position whose window
starts in a released page is refused without changing anything: a safe cache
miss in the sense of `extension/llm/batching/README.md`. The boundary only
rises, so after a step every position from `max(boundary before the step,
len - R)` is retained (page granularity may retain a little more); a rewind
does not bring released pages back and keeps the boundary where it was
(except that a rewind to 0 resets it), and a clone inherits its source's.
So right after a rewind, fewer than `R` positions behind the new length may
be retained.

A ring sequence therefore holds at most `Pr + ceil(R / 64)` pages, during a
full-width step; decode holds about `ceil((W + R) / 64) + 1`. That bound times
`max_seqs`, plus the scratch page, is the ring pool's minimum extent, so every
sequence can step at once and admission never has to refuse a step for ring
pages. `R` defaults to one page: a prompt snapshot taken right after its
prefill needs none, and `R = max_write` would keep every ring sequence about
`W + max_write` positions resident, giving back most of the memory paging the
ring saves.

`R` is chosen at export (stated as `rollback_margin`). A runtime may keep a
smaller margin, but must not serve a program whose `max_pages_ring` cannot
hold the margin it keeps for every sequence.
