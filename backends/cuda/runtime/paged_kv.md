# Paged off-graph KV: runtime and graph contract

The `paged` off-graph KV layout keeps the batched-sequence step (`seq_cols`,
`seq_info`, one fused `sdpa_varlen` per layer) and replaces "one column per
sequence" with pages of a shared pool per window group. This file is the
contract between the lowering (`backends/cuda/passes/lower_offgraph_kv.py`,
`backends/cuda/triton/kernels/sdpa_varlen.py`) and the CUDA runtime cache
(`extension/llm/cache/paged_cache.{h,cpp}`,
`backends/cuda/runtime/cuda_paged_kv_cache.cpp`). Both sides implement every
formula below; keep them in step.

## Export

`export_solo.py --use-offgraph-kv-cache --kv-layout sequence --paged-kv
[--kv-rollback-margin N]` (BF16 KV; the vision methods of `--mmproj` are not
supported yet; `N` is kept in whole pages and at most `--max-seq-len`).
`export_dflash.py` takes the same flags for a DFlash or DFlash2 export; then
the target and the draft are both paged (see DFlash below). The lowering
manifest (compile spec `offgraph_kv_manifest`, JSON) carries:

| key | meaning |
| --- | --- |
| `layout` | `"paged"` |
| `maximum_capacity`, `max_write`, `layers` | as for every layout |
| `max_seqs`, `max_segments` | as batched-sequence; `max_segments == 2 * max_seqs` |
| `causal` | as batched-sequence; a DFlash draft states `causal: false` with `symmetric_window`, read over pages as on the column layout; `context_window` is refused, since it reads below the window and margin a paged sequence retains |
| `page_size` | 64 (tokens per page; fixed) |
| `page_table_cols_global` | `Pg = ceil(maximum_capacity / 64)`; present iff a flat layer exists |
| `max_pages_global` | declared global pool extent in pages, scratch page included; default `max_seqs * Pg + 1`; the lowering accepts any value >= 2 (a smaller pool is overcommitted and refuses steps at its extent), but the CUDA executors refuse to start unless it holds `max_sessions * ceil(max_session_tokens / 64) + 1` pages (see Runtime) |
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
The runtime binds layer storage declared `[max_pages * 64, H_kv, D]` as well.

The program only reads `seq_cols`, `seq_info` and the page tables. Neither
attention kernel writes `seq_info` or a page table (checked with the mutation
analysis AOTI uses to decide which kernel arguments to clone), so AOTI passes
them to the kernels in place rather than cloning them per launch. The runtime
writes them before each forward. Each constant's address stays fixed for the
program's life and is at least 16-byte aligned (the compiled kernels assume
it); the CUDA runtime puts them in one device block, each 256-byte aligned.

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

## Prefix capture

A prefix snapshot taken at a prompt's end can serve a later request that
shares the whole prompt at zero copy, but a request that shares only part of
it needs a clone at a shorter length, whose window starts up to `len - upto`
positions further back. With only the margin, such a clone is refused once
the prompt has grown past about `W + R` positions. While
`retain_history(seq, true)` is set (`BatchControl`, reached through
`Executor::retain_history`), a sequence keeps `max(R, max_write - 1)`
positions below its window instead, the reach of the column layout's ring of
`W + max_write - 1` rows, so its snapshot serves matches up to `max_write - 1`
positions behind its length, as the column layout does; further back still
misses on both layouts. `PrefixCache::PromptCapture::wrap` sets it on the
source before the prompt runs and clears it right after queueing the prompt's
clone, so only captured prompts, while they prefill, and their snapshots hold
the extra pages; the source decodes on with the margin, and a hit cloned from
a snapshot keeps the snapshot's pages only until its own first step. A
snapshot holds at most `Pr` ring pages, within the per-sequence bound; a
retaining source can need more during a full-width step, so a step the pool
could not otherwise admit, or whose memory cannot be mapped, first drops all
retention (later clones that needed it miss safely). Checkpoint captures
that the serving runtime queues from the prefill observer (`capture_at`)
keep the margin. Evicting a snapshot releases its pages by refcount.

`R` is chosen at export (`--kv-rollback-margin`, stated as `rollback_margin`)
and may be lowered at run time (`CudaExecutorConfig::kv_rollback_margin`,
Muse Glimmer `--kv_rollback_margin`; `CacheConfig::rollback_margin` in the
neutral cache). The runtime uses the config's margin, else the program's,
else 64, and refuses to start when the program's `max_pages_ring` cannot hold
it for every sequence.

## DFlash

A DFlash or DFlash2 export pages both models. The target's manifest and
constants are as above. The draft has its own manifest (`causal: false`,
`symmetric_window: true`, one page pool per window group of the draft's
layers, its own `max_write` = target step plus every owner's block) and
publishes the same constants under its own prefix, `get_draft_offgraph_kv_<key>`
next to `get_draft_offgraph_kv_max_seqs`; the runtime builds the draft's
cache from those (`configure_paged_cache` with that prefix).

* **Draft blocks.** A draft step declares, per owner, its new context then a
  block of `block` draft queries (`CacheGeometry::dflash_block_size`). Only the
  blocks are queried: `seq_info` row `i` is `(i * block, block, row, end)`.
  After the forward the runtime rewinds each owner by `block`, which gives back
  any page only the block used; the next draft overwrites those rows.
* **Margins.** Both rewinds stay within the rollback margin: the draft drops
  `block` positions after every step, and the target drops up to
  `block - 1` rejected proposals after every verification. So `R` must be at
  least `block` (`paged_shape` refuses a draft ring group with a smaller one;
  the export and the DFlash executor check it), which the default of one page
  holds for every Muse Glimmer draft.
* **Graphs.** A draft program captured in a CUDA graph (original DFlash's
  `draft_forward_N`) reads its page tables in place, as the target's do.
  DFlash2's dynamic draft method is not captured; it reads and writes the
  draft cache through the same tables.
* **Admission.** A draft step the draft cache refuses (no device memory for
  its pages) leaves both caches as they were, and its owners decode
  target-only for that step. A client rewind below either cache's retained
  boundary is refused before either cache is truncated.
* **Idle release.** The DFlash executor unmaps the draft's idle pages after the
  same quiet interval as the target's.

## Runtime (cache kind `batched-paged`)

`PagedCache` is the neutral, tensor-free half (pages, refcounts, page tables,
the `BatchControl` verbs); `CudaPagedCache` is the CUDA byte layer.
`CudaExecutor` selects it when the program exports `get_offgraph_kv_page_size`
(must be 64) next to `get_offgraph_kv_max_seqs`, takes `max_pages_global`,
`max_pages_ring` and `rollback_margin` from the program (defaults as above
when absent), and refuses a program whose stated `page_table_cols_*` or
`ring_window` disagree with its geometry. It also refuses limits the global
pool cannot hold: `max_sessions * ceil(max_session_tokens / 64) + 1` pages
must fit `max_pages_global`, as a cell pool must hold its sessions' cells, so
a resident session never finds the pool full mid-generation. `ModuleExecutor`
does the same for `cache_kind = "batched-paged"`, through the same function
(`configure_paged_cache` in `extension/llm/batching/executor_utils.h`).

What the runtime guarantees, beyond the per-step rules above:

* **Sequence slots.** `seq_new` hands out the lowest free slot in
  `[0, max_seqs)`; the slot is the sequence id and its page-table row.
* **One H2D per step.** `seq_info`, `seq_cols` and the page tables share one
  device block (in that order, ring table before global). Before each forward
  the runtime copies one prefix of a pinned mirror of that block: `seq_info`,
  the step's `seq_cols`, and the tables up to the last entry changed since the
  previous step. A step that changes no entry copies only `seq_info` +
  `seq_cols[:T]`. A step that changes a late entry also re-sends the unchanged
  entries before it, which is a single copy instead of one per changed range
  (about 530 KB per decode step at B=64 and 128K context, roughly 20 µs of
  PCIe). `OffGraphKVMetrics::upload_bytes_total` counts the bytes sent,
  cumulatively.
* **Copy-on-write.** `seq_clone` copies page ids and bumps refcounts; no bytes
  move. A shared page is copied, on the step stream before the forward, only
  when a second writer writes inside its filled rows, and only rows
  `[0, p % 64)` of it.
* **Memory.** Each group's storage is reserved at its declared extent and
  mapped in 2 MiB-granule chunks as pages are handed out (lowest free page
  first), ahead of need by an eighth of what is held; nothing moves, so no
  binding changes and no CUDA graph is recaptured. Admission
  (`declare_step`) maps the step's pages and refuses a step whose memory
  cannot be had, or whose group is at its declared extent. Where VMM is
  unavailable growth reallocates, copies and recaptures. A group whose widest
  buffer is at most 4 MiB is allocated whole up front: within one 2 MiB
  granule it is held whole and never grows; between 2 and 4 MiB it is mapped
  in place, so an idle trim may unmap its tail and a later step maps it back
  in place (no move, no rebind). Each group's
  pool decides on its own: a small or copying ring pool does not keep the
  global pool from mapping at admission, trimming or releasing idle pages.
  After the executor's compaction delay with no activity, idle pages past the
  last one in use are unmapped (`CudaKVCache::release_idle_memory`, called
  from `on_idle`).
* **Failure.** A forward that fails after `prepare_step` is fenced and its
  sequences return to where they stood (`abort_step`); a step whose copies or
  upload were only partly issued poisons the cache until `clear()`.
