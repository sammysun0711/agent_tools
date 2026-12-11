---
name: aiter-gemm-tuning
description: Tune or audit AITER dense GEMM dispatch on supported AMD GPUs. Use for collecting workload shapes, searching eligible backends for unscaled or quantized operands, replaying runtime tables and comparing per-shape latency.
---

# AITER GEMM tuning

Start at the GEMM the workload actually calls. Inspect the operand dtypes of each projection, including routers in quantized models. Use the [tuning and replay recipes](references/tune-and-replay.md) to map the call to a tuner, input schema and runtime table.

1. **Describe the call.** Record the rank-local `(M,N,K)` after sharding, fusion and graph padding. Capture the input, weight and output dtypes, bias, transpose or packing, strides and output ownership. For quantized operands, also record the encoding, scale shapes, scale storage order and group size.
2. **Resolve the incumbent.** Record the checkout, ROCm and library versions, GPU identity, gfx target and CU count. In the serving configuration, resolve the actual backend and solution for each requested call, including padded lookup and fallback. Keep the effective baseline table available for replay.
3. **Search eligible backends.** Choose a first pass from the [backend menu and search order](#backend-menu-and-search-order). Compare each pass against the measured incumbent. **For upstream `ROCm/aiter` CSV PRs, do not commit `libtype=hipblaslt` rows** (`ROCm/aiter#8387`, `#8490`, `#8406`): `hipb_mm` resolves saved `solidx` values against whatever `libhipblaslt` is installed without checking `kernelName`, so indices tuned on one ROCm build can dispatch a different kernel or return wrong outputs on another. Tune BF16 GEMMs with `csrc/gemm_a16w16/gemm_a16w16_tune.py --libtype all` **without `--with-hipblaslt`** (note `gradlib` is hipBLASLt-only on upstream `main`); reserve `--with-hipblaslt` strictly for pinned single-container / private-fork tuning. A native kernel ID also depends on its registry and revision. Give each pass a fresh winner CSV (`-o`) and candidate profile (`-o2`).
4. **Qualify through the public operator.** Load each table before AITER initializes its dispatch cache. Match the full key and selected kernel on replay. Compare output against a reference using the caller’s numerical contract, including quantization scales when present. Check eager execution, graph replay or caller-owned outputs according to the workload. Use matching native builds for tables compiled into CK dispatch.
5. **Measure and decide.** On the same GPU and inputs, alternate baseline and candidate order (`ABBA`). Warm up compilation and perform load-time weight preparation before timing. Match the workload’s weight reuse — always confirm candidates with **rotating weights** (cold L2/Infinity Cache), since cache-warm single-buffer timing and raw tuner timings can overstate small-M gains. Report timings in µs per GEMM, the statistic and the gain for each relevant condition. If no portable backend clears the requested gain floor (e.g. >3%), drop the row so the shape stays on default `torch`/upstream dispatch.
6. **Prune redundant exact-M rows and validate merged tables.** For an audit, report exceptions and any outstanding GPU checks. For a CSV update, edit the owner of the full dispatch key and recompute measured fields using the tuner’s operand widths. Before submitting, **prune newly added exact-M rows** whose `getPaddedM` (`gl ∈ {0, 1}`) fallback over the full merged CSV family already selects the identical `(libtype, kernelId/solidx, splitK, kernelName)` — verify 0 dispatch differences across all `M ∈ [1, 32768]`. Reload the merged tables and run `op_tests.tuning_tests.test_config_shape_collision`, `test_csv_validation`, and target-arch `test_run_config`. Count submitted CSV rows separately from evaluated shapes served via padded lookup.

## Backend menu and search order

For a focused search, **try FlyDSL, Opus, and ASM first, then CK and CK Tile** (omitting `hipblaslt` for upstream `ROCm/aiter` PRs), skipping tiers the traced operator cannot use. The table lists the backend menus for the tuners in the recipes. Check the installed tuner's `--help` and candidate filters for your gfx target, dtype, scales, layout and shape. Keep the incumbent if it wins the public replay.

| Tuner or public path | Backend menu | How to search |
| --- | --- | --- |
| Dense `tgemm.mm` | `flydsl`, `opus`, `asm`, `skinny`, `triton`, `torch` *(opt-in: `hipblaslt`)* | For upstream BF16/FP16 PRs, run `--libtype all` **without `--with-hipblaslt`** (or focused `--libtype flydsl,opus,asm`, plus `skinny`/`triton` where eligible, and `torch` as baseline). Only add `--with-hipblaslt` for pinned single-container / private-fork tuning where `libhipblaslt` cannot change. For scaled FP8 PTPC (`scaleAB=True`) on private forks, `--libtype hipblaslt --with-hipblaslt` may be used when the dense FlyDSL task builder skips scaled inputs. |
| Direct packed PTPC `gemm_a8w8_bpreshuffle` | `flydsl`, `ck`, `cktile`, `asm` | For FP8, try `--libtype flydsl`, then `--libtype ck,cktile`. In the reference tuner the ASM task builder emits INT8 candidates only. |
| FP32 K128 block-scale GEMM, ordinary or packed | `flydsl`, `opus`, `asm`, `ck`, `cktile` | Try `--libtype flydsl` when the target registry supports it. Then run `--libtype opus` and `--libtype asm` separately where the layout permits. Use `--libtype both` to compare CK and CK Tile. Keep `--preshuffle` on every packed search and replay. |
| Ordinary `gemm_a8w8`, CK dispatch | `ck` (fixed) | Run the CK tuner directly, omitting `--libtype`. If the public call dispatches to Triton on the target, follow that kernel’s tuning path. |

The dense and direct packed tuners accept comma-separated backend names. The block-scale tuner accepts one selector per invocation. For a full upstream BF16 sweep, use `--libtype all -k --shape_grouped` **without `--with-hipblaslt`** (matching `ROCm/aiter#8725`).

## Worked examples

- [BF16 GEMM](references/cases/bf16-gemm.md) uses a router projection to illustrate graph-derived M values, checkpoint-weight replay and preserving dispatch for neighboring shapes.
- [FP8 per-token/per-channel (PTPC) GEMM](references/cases/fp8-ptpc.md) shows how scale and weight layout select a hipBLASLt solution and how to replay it through `tgemm.mm`.
- [FP8 block-scale GEMM](references/cases/fp8-blockscale.md) illustrates ordinary and packed layouts, architecture-specific FlyDSL eligibility and comparison with incumbent kernels.
