# BF16 GEMM for the Qwen3.8 router

A Qwen3.8 TP2 EAGLE/MTP target verification step executed four token rows per graph request slot. At concurrency up to 32, the BF16 router reached M=72–128 with `N=512` and `K=2560`. Existing Opus rows covered verify buckets through M=64. The larger buckets used the Torch fallback. [PR description and results](https://github.com/apinge/aiter/pull/13)

The public call was `tgemm.mm(x_bf16, w_bf16, otype=torch.bfloat16)`. Use the dense `gemm_a16w16_tune.py` tuner for this call. Its `AITER_CONFIG_GEMM_BF16` rows use `dtype=outdtype=torch.bfloat16`, `bias=False`, `scaleAB=False` and `bpreshuffle=False` for ordinary, unscaled BF16 weights. [Dense tuning recipe](../tune-and-replay.md#unscaled-dense-gemm) · [Router configuration](https://github.com/apinge/aiter/blob/951581b4ffacc725a0828b769ccbceb60c893b53/aiter/configs/model_configs/qwen3_8_flash_next_tp2_mtp_router_bf16_tuned_gemm.csv)

## Select kernels and preserve neighboring dispatch

| Verified M | Selected backend | Solution ID | Reported latency reduction |
| --- | --- | ---: | ---: |
| 72, 80 | Opus | 10305 | 45.27–45.36% |
| 88, 96, 104, 112, 120, 128 | hipBLASLt | 90312 | 18.99–24.28% |

At M=72, the reported time fell from 9.9212 to 5.4297 µs per GEMM. At M=128 it fell from 9.8073 to 7.9444 µs. The solution search used an upstream checkout and final qualification used the serving fork on an 80-CU `gfx942` MI308X with `libhipblaslt.so.1.4`. [Published measurements](https://github.com/apinge/aiter/pull/13) · [Winner and guard rows](https://github.com/apinge/aiter/blob/951581b4ffacc725a0828b769ccbceb60c893b53/aiter/configs/model_configs/qwen3_8_flash_next_tp2_mtp_router_bf16_tuned_gemm.csv)

> **Upstream `ROCm/aiter` rule:** The `hipBLASLt 90312` rows above were valid only for that serving fork's pinned `libhipblaslt.so.1.4` container. For **upstream `ROCm/aiter` PRs**, do **not** commit `libtype=hipblaslt` rows (`ROCm/aiter#8387`, `#8490`, `#8725`, `#9445`) because `hipb_mm` resolves saved `solidx` values without verifying `kernelName` across ROCm versions. Tune with `csrc/gemm_a16w16/gemm_a16w16_tune.py --libtype all` (without `--with-hipblaslt`), keep only portable winners (`opus`, `asm`, `flydsl`, `triton`, `skinny`) that clear the gain floor under rotating-weight confirmation, and prune newly added exact-M rows whose `getPaddedM` fallback already selects the same kernel.

The new CSV has **8 measured winners and 56 explicit Torch rows**. Those extra rows preserve the prior fallback for the other integer values of M from 65 to 128 that padded lookup could otherwise redirect. Their measurement fields are empty. The PR’s default-loader audit over M=1–256 found exactly eight backend/solution changes. When checking a similar edit, compare effective dispatch for neighboring shapes as well as row counts. [Lookup implementation](https://github.com/apinge/aiter/blob/951581b4ffacc725a0828b769ccbceb60c893b53/aiter/tuned_gemm.py) · [PR validation](https://github.com/apinge/aiter/pull/13)

## Recheck the result

The PR benchmark captured 48 `tgemm.mm` calls with the actual checkpoint router weights and generated BF16 activations. On each of two GPUs it timed three rounds in BCCB, CBBC and BCCB order (B = baseline, C = candidate), using 100 graph replays per sample. Reported times are the mean of the two per-device medians, normalized per router GEMM. [Benchmark source](https://github.com/apinge/aiter/blob/951581b4ffacc725a0828b769ccbceb60c893b53/op_tests/bench_qwen38_mtp_router_gemm.py)

Across 20 verify buckets, five Opus variants and one hipBLASLt candidate passed all 240 candidate/device/shape FP32 reference checks with finite outputs and `rtol=0.02, atol=0.02`. These measurements cover router latency. [Test setup and results](https://github.com/apinge/aiter/pull/13)

For a focused replay at PR head `951581b`, run from the AITER checkout with the checkpoint available at `MODEL_PATH` and a compatible 80-CU `gfx942` visible as logical device 0. The candidate argument combines the baseline and overlay CSVs so lower buckets retain their original selections. To reproduce the published two-device protocol, pass two assigned logical devices to `--devices`.

```bash
WORK="$(mktemp -d)"
base_table=aiter/configs/model_configs/qwen3_8_flash_next_tp2_decode_bf16_tuned_gemm.csv
overlay="$PWD/aiter/configs/model_configs/qwen3_8_flash_next_tp2_mtp_router_bf16_tuned_gemm.csv"
git show "1cf62092f39fac89d9cdf54e2dc8978cbb4591f2:$base_table" > "$WORK/router-base.csv"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python op_tests/bench_qwen38_mtp_router_gemm.py \
  --model-path "$MODEL_PATH" --devices 0 --m 72 128 \
  --baseline-csv "$WORK/router-base.csv" --candidate-csv "$WORK/router-base.csv:$overlay" \
  --rounds 3 --replays 100 --output "$WORK/router-replay.json"
```
