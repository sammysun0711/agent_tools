# Tuning and replay recipes

Use the tuner that serves the workload’s public call in the target checkout. These are common dense GEMM routes. Follow the selected implementation if an architecture-specific branch delegates to another backend, such as Triton.

| Public call and contract | Tuner under `csrc/` | Runtime table override |
| --- | --- | --- |
| `aiter.tuned_gemm.tgemm.mm`, unscaled BF16 or FP16 | `gemm_a16w16/gemm_a16w16_tune.py` | `AITER_CONFIG_GEMM_BF16` |
| `tgemm.mm`, per-token/per-channel (PTPC) FP8 | Same dense tuner, with `scaleAB=True` | `AITER_CONFIG_GEMM_BF16` |
| `aiter.gemm_a8w8`, ordinary weights, CK path | `ck_gemm_a8w8/gemm_a8w8_tune.py` | `AITER_CONFIG_GEMM_A8W8` |
| `aiter.gemm_a8w8_bpreshuffle`, direct packed PTPC | `ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py` | `AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE` |
| `gemm_a8w8_blockscale` or `gemm_a8w8_blockscale_bpreshuffle`, FP32 K128 scales | `ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py`, with `--preshuffle` for packed weights | `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE` or `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE` |

## Before running a tuner

Start inside the intended AITER checkout with its compatible ROCm PyTorch and backend dependencies. Use the assigned GPU mapping. On an unmasked host, set `HIP_VISIBLE_DEVICES` to the requested physical GPU before starting Python. Match the PCI bus or UUID to logical device 0. `--mp 1` selects a worker count.

```bash
export AITER_SRC="$(git rev-parse --show-toplevel)"
export WORK="$(mktemp -d)"
export PYTHONPATH="$AITER_SRC${PYTHONPATH:+:$PYTHONPATH}"
M=128 N=1024 K=4096  # Replace with a rank-local shape from the workload
git -C "$AITER_SRC" rev-parse HEAD
python - <<'PY'
import aiter, torch
print(aiter.__file__, torch.__version__, torch.version.hip)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, p.gcnArchName, p.multi_processor_count,
          getattr(p, "uuid", None), getattr(p, "pci_bus_id", None))
PY
```

Snapshot the effective serving table and relevant environment overrides before the search. Check the local tuner's `--help` and registry for candidates it will actually run. Use separate paths for input shapes (`-i`), runtime winners (`-o`) and the candidate profile (`-o2`). A fresh output file avoids skipping shapes previously tuned to another backend.

## Unscaled dense GEMM

For ordinary bias-free BF16 linear projections, the public call is `tgemm.mm(x, w, otype=torch.bfloat16)` with `X[M,K]` and `W[N,K]`. The input row has `dtype=outdtype=torch.bfloat16`, `scaleAB=False` and `bpreshuffle=False`. Set the bias, input/output dtypes and packing to match the actual call. Use `X.float() @ W.float().T` plus any bias as a reference, then compare in the requested output dtype.

```bash
DENSE="$AITER_SRC/csrc/gemm_a16w16/gemm_a16w16_tune.py"
printf 'M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle\n%s,%s,%s,False,torch.bfloat16,torch.bfloat16,False,False\n' \
  "$M" "$N" "$K" > "$WORK/bf16-input.csv"
python "$DENSE" -i "$WORK/bf16-input.csv" -o "$WORK/bf16.csv" \
  --libtype all --with-hipblaslt --mp 1 -o2 "$WORK/bf16-profile.csv"
python "$DENSE" -i "$WORK/bf16-input.csv" --run_config "$WORK/bf16.csv"
```

This example requests a multi-backend comparison, including the opt-in hipBLASLt search. For an eligible dense FlyDSL-only search, use `--libtype flydsl` with a fresh output path. On checkouts offering the comma-separated backend selector, `--libtype opus,hipblaslt --with-hipblaslt` targets those two alternatives. Verify the returned `libtype`, `solidx`, kernel name and split-K at the public call. A hipBLASLt solution number is specific to its library version and device.

## FP8 per-token/per-channel GEMM

Match the workload’s FP8 encoding after checkpoint loading. For the E4M3 recipes, resolve the dtype on the GPU used by the caller.

```bash
FP8_DTYPE="$(python - <<'PY'
import torch
from aiter import dtypes
assert dtypes.fp8 in (torch.float8_e4m3fn, torch.float8_e4m3fnuz), dtypes.fp8
print(dtypes.fp8)
PY
)"
```

Use `aiter.tuned_gemm.tgemm.mm` for both ordinary and preshuffled weights on this route. Pass contiguous FP32 `scale_a[M,1]` and `scale_b[1,N]` with the caller’s output dtype. For ordinary layout pass the original `W_fp8[N,K]`. For the packed 16×16 layout pass the tensor returned by `shuffle_weight(W_fp8, layout=(16,16))` with its metadata. A reference for either layout is `(X_fp8.float() * scale_a) @ (W_fp8.float() * scale_b.reshape(N,1)).T`. The dense hipBLASLt search uses `scaleAB=True`, `--libtype hipblaslt --with-hipblaslt` and the `AITER_CONFIG_GEMM_BF16` table.

```bash
DENSE="$AITER_SRC/csrc/gemm_a16w16/gemm_a16w16_tune.py"
printf 'M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle\n' > "$WORK/ptpc-input.csv"
for packed in False True; do
  printf '%s,%s,%s,False,%s,torch.bfloat16,True,%s\n' \
    "$M" "$N" "$K" "$FP8_DTYPE" "$packed" >> "$WORK/ptpc-input.csv"
done
CACHE_INVALIDATE_BUFFERS=1 python "$DENSE" -i "$WORK/ptpc-input.csv" \
  --libtype hipblaslt --with-hipblaslt --mp 1 \
  -o "$WORK/ptpc.csv" -o2 "$WORK/ptpc-profile.csv"
python "$DENSE" -i "$WORK/ptpc-input.csv" --run_config "$WORK/ptpc.csv"
```

## Direct packed PTPC through `gemm_a8w8_bpreshuffle`

Use this recipe when the trace directly calls `aiter.gemm_a8w8_bpreshuffle`. This operator reads `AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE` and takes packed weights, per-token `[M,1]` and per-channel `[N,1]` FP32 scales. The command below searches its packed PTPC registry for eligible FlyDSL candidates.

```bash
DIRECT="$AITER_SRC/csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py"
printf 'M,N,K,q_dtype_w\n%s,%s,%s,%s\n' "$M" "$N" "$K" "$FP8_DTYPE" > "$WORK/direct-input.csv"
python "$DIRECT" --libtype flydsl --mp 1 -i "$WORK/direct-input.csv" \
  -o "$WORK/direct.csv" -o2 "$WORK/direct-profile.csv"
python "$DIRECT" -i "$WORK/direct-input.csv" --run_config "$WORK/direct.csv"
```

## FP8 K128 block scaling

For K-aligned shapes, logical activation scales are `[M,K/128]` and row-major weight scales are `[ceil(N/128),K/128]`. Apply the two scales to each 128-wide K partial dot product **before summing the groups**. Ordinary weights use contiguous row-major activation scales. The packed 16×16 path uses `shuffle_weight(W_fp8, layout=(16,16))` and K-group-major activation-scale storage, exposed with the same logical shape. For row-major `sx` this is `sx.T.contiguous().view_as(sx)`. A quantizer that emits K-group-major scales can supply them directly.

Use `--libtype flydsl` first when the native tuner registers a matching target, shape, dtype and layout. For a wider comparison use `--libtype all` where supported, with separate outputs. Include `--splitK` when testing eligible split-K alternatives. Replay packed winners with `--preshuffle` as well.

```bash
BLOCK="$AITER_SRC/csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py"
printf 'M,N,K\n%s,%s,%s\n' "$M" "$N" "$K" > "$WORK/block-input.csv"
for layout in ordinary packed; do
  flags=()
  if [[ "$layout" == packed ]]; then flags=(--preshuffle); fi
  winner="$WORK/block-$layout-flydsl.csv"
  python "$BLOCK" -i "$WORK/block-input.csv" -o "$winner" \
    "${flags[@]}" --libtype flydsl --mp 1 -o2 "$WORK/block-$layout-profile.csv"
  python "$BLOCK" -i "$WORK/block-input.csv" "${flags[@]}" --run_config "$winner"
done
```

## Check serving dispatch and summarize paired timings

Use absolute table paths before importing AITER in each replay process. Where supported, `--compare` benchmarks the production operator before and after tuning. With the `--run_config TUNED_CSV` interface shown above, replay takes its shape list from the named table. To check neighbors that have no row, explicitly enumerate their M values through the serving resolver in a baseline process and a candidate process. Compare the effective backend, solution and split-K, then exercise any newly selected kernel through the public call.

Where CK or CK Tile builds embed different lookup tables, give each arm a separate `AITER_JIT_DIR`. An isolated candidate CSV is useful for screening. Validate the final normally merged tables for serving coverage.

The [pair summarizer](../scripts/summarize_pairs.py) accepts per-GEMM GPU times with columns `M,N,K,weight_mode,seed,pair,base_us,tuned_us`. Each row is one measured pair. Add columns such as `dtype`, `outdtype`, `scaleAB`, `layout`, `gfx` or solution IDs to group distinct comparisons. Normalize graph time by the number of GEMMs timed. Use the measurement’s original estimator when reproducing a reported result.

```bash
python "$SKILL_DIR/scripts/summarize_pairs.py" pairs.csv --min-gain-pct 3 > summary.csv
```

Set `SKILL_DIR` to this skill’s directory. The 3% floor here is an example. The helper reports the median of `100 × (1 − tuned_us / base_us)` across matched pairs, the range of seed medians, and whether the unrounded gain clears the requested floor. Check the reported groups against the requested shapes and conditions. Throughput is `2 × M × N × K / (us × 10⁶)` TFLOP/s.
