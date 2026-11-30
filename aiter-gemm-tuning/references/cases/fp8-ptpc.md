# FP8 per-token/per-channel GEMM with hipBLASLt

The MI300X tuning guide replayed 21 projection shapes with ordinary and 16×16 preshuffled weights through `aiter.tuned_gemm.tgemm.mm`. On its 304-CU `gfx942` GPU, the call took E4M3 FNUZ activations `X[M,K]` and weights `W[N,K]`, with one FP32 scale per token (`[M,1]`), one per output channel (`[1,N]`), and BF16 output. Both scales multiply the complete dot product. [Guide at the tested revision](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/docs/mi300x-fp8-gemm-tuning-guide.md#41-fp8-ptpc-hipblaslt-gemm)

## Call the same operator with either weight layout

Start with the quantized GPU tensors and their dequantization scales. Prepare the packed weight once at weight load. Pass the tensor returned by `shuffle_weight` so `tgemm.mm` can read its layout metadata. [Guide API and layout definition](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/docs/mi300x-fp8-gemm-tuning-guide.md#11-per-tokenper-channel-ptpc-fp8-gemm)

```python
import torch
from aiter.ops.shuffle import shuffle_weight
from aiter.tuned_gemm import tgemm

scale_a = token_scales.reshape(-1, 1).float().contiguous()    # [M, 1]
scale_b = channel_scales.reshape(1, -1).float().contiguous()  # [1, N]
W_packed = shuffle_weight(W_fp8, layout=(16, 16))

Y_ordinary = tgemm.mm(X_fp8, W_fp8, otype=torch.bfloat16, scale_a=scale_a, scale_b=scale_b)
Y_packed = tgemm.mm(X_fp8, W_packed, otype=torch.bfloat16, scale_a=scale_a, scale_b=scale_b)
```

Tune both layouts with `csrc/gemm_a16w16/gemm_a16w16_tune.py --libtype hipblaslt --with-hipblaslt`. For each `(M,N,K)`, use two rows with `bias=False`, `dtype=torch.float8_e4m3fnuz`, `outdtype=torch.bfloat16` and `scaleAB=True`. Set `bpreshuffle=False` for `W_fp8` and `bpreshuffle=True` for `W_packed`. Point `AITER_CONFIG_GEMM_BF16` at the resulting winner CSV before importing AITER in the replay process. The guide’s layout comparison requires both rows in that table. [Guide tuning procedure](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/docs/mi300x-fp8-gemm-tuning-guide.md#21-tune-a-ptpc-fp8-gemm) · [Tuner input](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/op_tests/op_benchmarks/mi300x_fp8_gemm/configs/ptpc-tune-input.csv) · [Local tuning recipe](../tune-and-replay.md#fp8-per-tokenper-channel-gemm)

## What changed with weight layout?

| (M, N, K) | Ordinary `solidx` | Ordinary µs | Packed `solidx` | Packed µs | Latency reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| (8192, 4096, 32768) | 261367 | 1915.87 | 278514 | 1847.41 | 3.57% |
| (8192, 1536, 4096) | 261357 | 113.07 | 277816 | 95.84 | 15.24% |

The percentages compare the two published public-call medians, `100 × (1 − packed_us / ordinary_us)`, with weight packing outside the timed region. For a caller already serving packed weights, compare a proposed solution to its existing **packed** selection to measure a retune gain. The recorded IDs apply to the guide’s hipBLASLt 1.2.1 installation. [Per-layout results and raw timing samples](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/op_tests/op_benchmarks/mi300x_fp8_gemm/results/ptpc-customer-replay.csv)

## Replay one shape

From the guide checkout at `41fa0d6`, expose the 304-CU MI300X as logical GPU 0. The command below replays the published winner CSV. To check a fresh tune, pass its winner CSV to `--table`. The runner verifies the backend, solution ID and kernel name for each layout and compares sampled eager and graph outputs to a CPU FP64 reference. Each layout’s median covers 24 HIP-event samples, with three GEMMs per timed graph and layout order reversed across paired rounds. [Public replay code](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/op_tests/op_benchmarks/mi300x_fp8_gemm/benchmark_fp8_ptpc_gemm.py) · [Reference and error checks](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/op_tests/op_benchmarks/mi300x_fp8_gemm/common.py)

```bash
bench=op_tests/op_benchmarks/mi300x_fp8_gemm
work="$(mktemp -d)"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python "$bench/benchmark_fp8_ptpc_gemm.py" \
  --shape 8192 4096 32768 --table "$bench/configs/ptpc.csv" \
  --rounds 8 --groups 3 --ops 3 --output "$work/ptpc-replay"
```
