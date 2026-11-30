# FlyDSL block-scale GEMM in ROCm/aiter #8765

PR #8765 evaluates an eight-wave FlyDSL kernel for legacy FP8 GEMM with FP32 K128 block scales on `gfx942`, alongside the existing `gfx950` implementation. The public calls are `gemm_a8w8_blockscale` for ordinary weights and `gemm_a8w8_blockscale_bpreshuffle` for packed weights. The registry below is pinned to PR revision `c2dfee2` so the IDs and constraints can be checked even if the PR changes. [PR description, measurements and testing](https://github.com/ROCm/aiter/pull/8765) · [Kernel registry](https://github.com/ROCm/aiter/blob/c2dfee2fe75f1cc9100bc3b38f55eb7d5dbb5a9e/aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py)

## Select an eligible candidate

| gfx target at this revision | FP8 operands | Ordinary / packed IDs | Shape alignment |
| --- | --- | --- | --- |
| `gfx942` | E4M3FNUZ | 2 / 3 | Positive M, N divisible by 16, K a positive multiple of 128 |
| `gfx950` | E4M3FN | 0 / 1 | Positive M, K a positive multiple of 256, N divisible by 8 for ordinary or 16 for packed |

`kernel_fits_shape` also checks descriptor spans and the gfx-specific limits. For example, `(4096,4096,128)` passes its shape filter on `gfx942` and fails the K alignment on `gfx950`. Match `gfx`, the B-layout suffix (`ps0` or `ps1`), the full kernel name and the ID to the runtime row. Both kernels support BF16 and FP16 output. The historical `B16` token in the name serves both output types. [Registry and checks](https://github.com/ROCm/aiter/blob/c2dfee2fe75f1cc9100bc3b38f55eb7d5dbb5a9e/aiter/ops/flydsl/gemm_tune/flydsl_gemm_a8w8_blockscale_common.py) · [Runtime adapter](https://github.com/ROCm/aiter/blob/c2dfee2fe75f1cc9100bc3b38f55eb7d5dbb5a9e/aiter/ops/flydsl/gemm_a8w8_blockscale.py)

After the change lands in the target checkout, start the native block-scale tuner with `--libtype flydsl`. Use `--preshuffle` for both search and replay of packed weights. Compare each candidate with the public operator’s incumbent for the **same** weight layout. [Tuner commands](../tune-and-replay.md#fp8-k128-block-scaling) · [PR tuner documentation](https://github.com/ROCm/aiter/blob/c2dfee2fe75f1cc9100bc3b38f55eb7d5dbb5a9e/csrc/ck_gemm_a8w8_blockscale/README.md)

## What the measurements changed

At `(M,N,K) = (4096,4096,16384)`, the PR reports these **throughput** comparisons. All four comparisons use their device and layout’s own incumbent. [Performance tables](https://github.com/ROCm/aiter/pull/8765)

| Device as reported | Weight layout | Incumbent TFLOP/s | FlyDSL TFLOP/s |
| --- | --- | ---: | ---: |
| MI300 | Ordinary | 631 (CK) | 1052 |
| MI300 | Packed | 939 (ASM) | 1085 |
| MI308 | Ordinary | 265.2 (CK) | 404.5 |
| MI308 | Packed | 408.2 (ASM) | 424.5 |

On the 80-CU MI308X, the authors switched **247 of 839** packed rows across four model tables. Summed per-shape time fell from **351,286 to 301,182 µs** (1.166× speedup). They alternated kernels, used the fastest round for each arm across three runs, and rechecked 33 close rows over eight additional rounds against a 1% floor. Reproduce that statistic when comparing with the PR. For a new paired-median audit, retain individual paired times and label the estimator. [MI308X results and timing protocol](https://github.com/ROCm/aiter/pull/8765)

In the same PR, the MI300X MiMo retune used a broader search and a different acceptance rule. A row changed when both the tuner’s `--compare` and an independent public A–B–B–A run showed at least 2% improvement. Among 71 packed rows in that retune, 46 selected FlyDSL, 13 ASM split-K and 12 CK. [MiMo retune commit](https://github.com/ROCm/aiter/commit/aea996fb9abb0c01da49c15a64768cf7fe8b6722)

When applying the same technique to another target, check both dispatch coverage and numerical behavior.

- **Effective coverage.** In the reported MI300X packed sweep, 115 of 816 shapes gained an exact row and another 35 reached one through padded M. Replay the newly covered token counts when adding a row to a shared table.
- **Numerics.** The PR reports bitwise agreement on switched MI308X CK rows and found a prior OPUS candidate could be nondeterministic on signed data. Run the selected public operator on signed inputs, including supported output types and tile tails. Use the measured baseline, accuracy tolerance and gain floor appropriate to the workload. [PR evidence](https://github.com/ROCm/aiter/pull/8765) · [Updated operator test](https://github.com/ROCm/aiter/blob/c2dfee2fe75f1cc9100bc3b38f55eb7d5dbb5a9e/op_tests/test_gemm_a8w8_blockscale.py)

For an example comparing PTPC and K128 scaling, the original guide includes replay helpers specific to a 304-CU `gfx942` MI300X. Its saved solution IDs belong to that checkout and software stack. [MI300X FP8 tuning guide](https://github.com/sammysun0711/aiter/blob/41fa0d6e41798f93970c69d7e95cb749e80c344d/docs/mi300x-fp8-gemm-tuning-guide.md)
