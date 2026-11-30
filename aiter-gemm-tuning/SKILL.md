---
name: aiter-gemm-tuning
description: Tune or audit AITER dense GEMM dispatch on supported AMD GPUs. Use for collecting workload shapes, searching eligible backends for unscaled or quantized operands, replaying runtime tables and comparing per-shape latency.
---

# AITER GEMM tuning

Start at the GEMM the workload actually calls. Inspect the operand dtypes of each projection, including routers in quantized models. Use the [tuning and replay recipes](references/tune-and-replay.md) to map the call to a tuner, input schema and runtime table.

1. **Describe the call.** Record the rank-local `(M,N,K)` after sharding, fusion and graph padding. Capture the input, weight and output dtypes, bias, transpose or packing, strides and output ownership. For quantized operands, also record the encoding, scale shapes, scale storage order and group size.
2. **Resolve the incumbent.** Record the checkout, ROCm and library versions, GPU identity, gfx target and CU count. In the serving configuration, resolve the actual backend and solution for each requested call, including padded lookup and fallback. Keep the effective baseline table available for replay.
3. **Search eligible backends.** Choose a first pass from the [backend menu and search order](#backend-menu-and-search-order). Compare each pass against the measured incumbent. A hipBLASLt `solidx` depends on the installed library and target. A native kernel ID depends on its registry and revision. Give each pass a fresh winner CSV (`-o`) and candidate profile (`-o2`).
4. **Qualify through the public operator.** Load each table before AITER initializes its dispatch cache. Match the full key and selected kernel on replay. Compare output against a reference using the caller’s numerical contract, including quantization scales when present. Check eager execution, graph replay or caller-owned outputs according to the workload. Use matching native builds for tables compiled into CK dispatch.
5. **Measure and decide.** On the same GPU and inputs, alternate baseline and candidate order. Warm up compilation and perform load-time weight preparation before timing. Match the workload’s weight reuse. Repeated reads of one buffer and cycling through per-layer weights can produce different winners. Report timings in µs per GEMM, the statistic and the gain for each relevant condition. Distinguish a slowdown from a positive gain below a requested floor.
6. **Apply only the requested scope.** For an audit, report exceptions and any outstanding GPU checks. For a CSV update, edit the owner of the full dispatch key. Recompute measured fields using the tuner’s operand widths. Reload the merged tables and verify exact and neighboring M values that can reach an edited row. Count measured winners separately from rows added to preserve an incumbent.

## Backend menu and search order

For a focused search, **try FlyDSL and hipBLASLt first, then Opus and ASM, then CK and CK Tile**, skipping tiers the traced operator cannot use. The table lists the backend menus for the tuners in the recipes. Check the installed tuner's `--help` and candidate filters for your gfx target, dtype, scales, layout and shape. Keep the incumbent if it wins the public replay.

| Tuner or public path | Backend menu | How to search |
| --- | --- | --- |
| Dense `tgemm.mm` | `flydsl`, `hipblaslt`, `opus`, `asm`, `skinny`, `triton`, `torch` | For BF16/FP16 inputs, start with `--libtype hipblaslt,flydsl --with-hipblaslt` where eligible, then try `--libtype opus,asm`. Include `skinny` early for eligible small-M projections, `triton` for supported ordinary BF16 calls, and `torch` for an ordinary-weight baseline. For scaled FP8 PTPC (`scaleAB=True`), start with `--libtype hipblaslt --with-hipblaslt` when the dense FlyDSL task builder skips scaled inputs. |
| Direct packed PTPC `gemm_a8w8_bpreshuffle` | `flydsl`, `ck`, `cktile`, `asm` | For FP8, try `--libtype flydsl`, then `--libtype ck,cktile`. In the reference tuner the ASM task builder emits INT8 candidates only. |
| FP32 K128 block-scale GEMM, ordinary or packed | `flydsl`, `opus`, `asm`, `ck`, `cktile` | Try `--libtype flydsl` when the target registry supports it. Then run `--libtype opus` and `--libtype asm` separately where the layout permits. Use `--libtype both` to compare CK and CK Tile. Keep `--preshuffle` on every packed search and replay. |
| Ordinary `gemm_a8w8`, CK dispatch | `ck` (fixed) | Run the CK tuner directly, omitting `--libtype`. If the public call dispatches to Triton on the target, follow that kernel’s tuning path. |

The dense and direct packed tuners accept comma-separated backend names. The block-scale tuner accepts one selector per invocation. For a full sweep, use `--libtype all` where available and include `--with-hipblaslt` on the dense tuner to enable hipBLASLt in that sweep.

## Worked examples

- [BF16 GEMM](references/cases/bf16-gemm.md) uses a router projection to illustrate graph-derived M values, checkpoint-weight replay and preserving dispatch for neighboring shapes.
- [FP8 per-token/per-channel (PTPC) GEMM](references/cases/fp8-ptpc.md) shows how scale and weight layout select a hipBLASLt solution and how to replay it through `tgemm.mm`.
- [FP8 block-scale GEMM](references/cases/fp8-blockscale.md) illustrates ordinary and packed layouts, architecture-specific FlyDSL eligibility and comparison with incumbent kernels.
