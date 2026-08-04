#!/usr/bin/env python3
"""Standalone TP AITER custom-all-reduce correctness/NaN reproducer.

Run this file with ``torchrun`` (normally through
``run_aiter_allreduce_nan_repro.sh``).  Each rank loads one local input tensor,
computes an RCCL reference sum, then compares AITER custom all-reduce against
that reference in eager mode and/or CUDA-graph replay.

Input directory format:

    rank0.pt
    rank1.pt
    ...

Each file may contain a tensor directly or a mapping with an ``input`` tensor.
Alternatively, ``--input-file`` loads one captured tensor on every TP rank,
which is useful when only one exact rank-local failure input was preserved.
When no input directory is supplied, deterministic finite BF16 tensors are
generated from ``--shape`` and ``--seed``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _parse_shape(raw: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid shape {raw!r}") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError("shape dimensions must be positive")
    return shape


def _rank_input_path(input_dir: Path, rank: int) -> Path:
    candidates = (
        input_dir / f"rank{rank}.pt",
        input_dir / f"rank_{rank}.pt",
        input_dir / f"input_rank{rank}.pt",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    names = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(f"rank {rank}: no input file in {input_dir}; tried {names}")


def _extract_tensor(payload: Any, path: Path) -> torch.Tensor:
    if isinstance(payload, torch.Tensor):
        tensor = payload
    elif isinstance(payload, dict) and isinstance(payload.get("input"), torch.Tensor):
        tensor = payload["input"]
    else:
        raise TypeError(
            f"{path} must contain a tensor or a mapping with tensor key 'input'"
        )
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    return tensor.detach().contiguous()


def _load_or_generate_input(
    args: argparse.Namespace, rank: int
) -> tuple[torch.Tensor, str]:
    if args.input_dir is not None or args.input_file is not None:
        path = (
            _rank_input_path(args.input_dir, rank)
            if args.input_dir is not None
            else args.input_file
        )
        assert path is not None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            # Compatibility with older PyTorch releases lacking weights_only.
            payload = torch.load(path, map_location="cpu")
        tensor = _extract_tensor(payload, path)
        source = str(path.resolve())
        if args.dtype != "auto" and tensor.dtype != DTYPES[args.dtype]:
            raise ValueError(
                f"rank {rank}: {path} dtype is {tensor.dtype}, expected {DTYPES[args.dtype]}"
            )
        if args.shape is not None and tuple(tensor.shape) != args.shape:
            raise ValueError(
                f"rank {rank}: {path} shape is {tuple(tensor.shape)}, "
                f"expected {args.shape}"
            )
    else:
        if args.dtype == "auto":
            raise ValueError("--dtype auto requires --input-dir or --input-file")
        shape = args.shape or (1, 4096)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed + rank)
        tensor = torch.randn(shape, generator=generator, dtype=torch.float32)
        tensor = tensor.to(DTYPES[args.dtype]).contiguous()
        source = f"synthetic(seed={args.seed + rank},shape={shape})"

    if tensor.dtype not in DTYPES.values():
        raise ValueError(f"rank {rank}: unsupported input dtype {tensor.dtype}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"rank {rank}: input already contains NaN or Inf")
    return tensor, source


def _compare(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    finite = bool(torch.isfinite(actual).all().item())
    if finite:
        delta = (actual.float() - expected.float()).abs()
        max_abs = float(delta.max().item())
        close = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol))
    else:
        max_abs = float("inf")
        close = False
    return {"finite": finite, "allclose": close, "max_abs": max_abs}


def _collective_failure(cpu_group: dist.ProcessGroup, local_failed: bool) -> bool:
    flag = torch.tensor([int(local_failed)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=cpu_group)
    return bool(flag.item())


def _dump_rank_input(
    output_dir: Path,
    rank: int,
    tensor: torch.Tensor,
    source: str,
) -> None:
    torch.save(
        {
            "input": tensor.detach().cpu(),
            "rank": rank,
            "source": source,
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
        },
        output_dir / f"rank{rank}.pt",
    )


def _capture_graphs(
    ca_comm: Any,
    base_input: torch.Tensor,
    *,
    graph_count: int,
    calls_per_graph: int,
    cpu_group: dist.ProcessGroup,
) -> list[tuple[torch.cuda.CUDAGraph, list[torch.Tensor], list[torch.Tensor]]]:
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    shared_pool = torch.cuda.graph_pool_handle()
    captured = []

    for graph_index in range(graph_count):
        static_inputs = [base_input.clone() for _ in range(calls_per_graph)]

        # Pay one-time kernel setup costs before capture.  This is deliberately
        # the same direct AITER communicator used inside the graph.
        with torch.cuda.stream(capture_stream):
            warmup_outputs = [
                ca_comm.custom_all_reduce(value) for value in static_inputs
            ]
            if any(value is None for value in warmup_outputs):
                raise RuntimeError("AITER declined the observed input shape in warmup")
        capture_stream.synchronize()
        dist.barrier(group=cpu_group)

        graph = torch.cuda.CUDAGraph()
        with ca_comm.capture():
            with torch.cuda.graph(graph, pool=shared_pool, stream=capture_stream):
                static_outputs = [
                    ca_comm.custom_all_reduce(value) for value in static_inputs
                ]
        if any(value is None for value in static_outputs):
            raise RuntimeError("AITER declined the observed input shape during capture")
        capture_stream.synchronize()
        dist.barrier(group=cpu_group)
        captured.append((graph, static_inputs, static_outputs))

        if dist.get_rank() == 0:
            print(
                f"captured graph {graph_index + 1}/{graph_count} "
                f"calls={calls_per_graph}",
                flush=True,
            )

    torch.cuda.current_stream().wait_stream(capture_stream)
    return captured


def _write_failure_dump(
    output_dir: Path,
    rank: int,
    *,
    phase: str,
    iteration: int,
    graph_index: int | None,
    call_index: int | None,
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    reference: torch.Tensor,
    comparison: dict[str, Any],
) -> None:
    suffix = f"{phase}_iter{iteration}"
    if graph_index is not None:
        suffix += f"_graph{graph_index}_call{call_index}"
    torch.save(
        {
            "input": input_tensor.detach().cpu(),
            "output": output_tensor.detach().cpu(),
            "reference": reference.detach().cpu(),
            "rank": rank,
            "phase": phase,
            "iteration": iteration,
            "graph_index": graph_index,
            "call_index": call_index,
            "comparison": comparison,
        },
        output_dir / f"failure_rank{rank}_{suffix}.pt",
    )


def _run(args: argparse.Namespace) -> int:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != args.world_size:
        raise ValueError(
            f"torchrun WORLD_SIZE={world_size}, expected --world-size={args.world_size}"
        )

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    ensure_model_parallel_initialized(world_size, 1)

    tp_group = get_tp_group()
    cpu_group = tp_group.cpu_group
    device_group = tp_group.device_group
    ca_comm = tp_group.device_communicator.ca_comm
    if ca_comm is None or ca_comm.disabled:
        raise RuntimeError("AITER CustomAllreduce was not constructed or is disabled")

    cpu_input, source = _load_or_generate_input(args, rank)
    metadata = (tuple(cpu_input.shape), str(cpu_input.dtype), cpu_input.numel())
    gathered_metadata: list[Any] = [None] * world_size
    dist.all_gather_object(gathered_metadata, metadata, group=cpu_group)
    if any(item != metadata for item in gathered_metadata):
        raise ValueError(f"rank input metadata differ: {gathered_metadata}")

    gpu_input = cpu_input.to(device, non_blocking=False)
    input_bytes = gpu_input.numel() * gpu_input.element_size()
    if input_bytes % 16:
        raise ValueError(f"input byte size {input_bytes} is not divisible by 16")
    if not ca_comm.should_custom_ar(gpu_input):
        raise RuntimeError(
            f"AITER should_custom_ar rejected shape={tuple(gpu_input.shape)} "
            f"dtype={gpu_input.dtype} bytes={input_bytes}"
        )

    output_dir_value: list[Any] = [None]
    if rank == 0:
        chosen = args.output_dir
        if chosen is None:
            chosen = Path("logs/aiter_allreduce_minirepro") / time.strftime(
                "%Y%m%d_%H%M%S", time.gmtime()
            )
        chosen.mkdir(parents=True, exist_ok=True)
        output_dir_value[0] = str(chosen.resolve())
    dist.broadcast_object_list(output_dir_value, src=0, group=cpu_group)
    output_dir = Path(output_dir_value[0])
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dump_inputs:
        _dump_rank_input(output_dir, rank, gpu_input, source)
    dist.barrier(group=cpu_group)

    reference = gpu_input.clone()
    dist.all_reduce(reference, op=dist.ReduceOp.SUM, group=device_group)
    torch.cuda.synchronize()
    if not bool(torch.isfinite(reference).all().item()):
        raise RuntimeError("RCCL reference unexpectedly contains NaN or Inf")

    summary: dict[str, Any] = {
        "status": "running",
        "host": socket.gethostname(),
        "world_size": world_size,
        "shape": tuple(gpu_input.shape),
        "dtype": str(gpu_input.dtype),
        "input_bytes_per_rank": input_bytes,
        "input_source": (
            "captured-per-rank"
            if args.input_dir
            else "captured-shared"
            if args.input_file
            else "synthetic"
        ),
        "mode": args.mode,
        "eager_iterations": args.eager_iterations,
        "graph_iterations": args.iterations,
        "graph_count": args.graphs,
        "calls_per_graph": args.calls_per_graph,
        "atol": args.atol,
        "rtol": args.rtol,
        "torch_version": torch.__version__,
    }
    failures: list[dict[str, Any]] = []

    try:
        if args.mode in {"eager", "both"}:
            for _ in range(args.warmup):
                warmup = ca_comm.custom_all_reduce(gpu_input)
                if warmup is None:
                    raise RuntimeError("AITER custom all-reduce returned None")
            torch.cuda.synchronize()

            for iteration in range(1, args.eager_iterations + 1):
                output = ca_comm.custom_all_reduce(gpu_input)
                if output is None:
                    raise RuntimeError("AITER custom all-reduce returned None")
                comparison = _compare(
                    output, reference, atol=args.atol, rtol=args.rtol
                )
                local_failed = not (
                    comparison["finite"] and comparison["allclose"]
                )
                if local_failed:
                    _write_failure_dump(
                        output_dir,
                        rank,
                        phase="eager",
                        iteration=iteration,
                        graph_index=None,
                        call_index=None,
                        input_tensor=gpu_input,
                        output_tensor=output,
                        reference=reference,
                        comparison=comparison,
                    )
                    failures.append(
                        {"phase": "eager", "iteration": iteration, **comparison}
                    )
                if _collective_failure(cpu_group, local_failed):
                    break

            if rank == 0 and not failures:
                print(
                    f"eager AITER vs RCCL: PASS ({args.eager_iterations} iterations)",
                    flush=True,
                )

        if not failures and args.mode in {"graph", "both"}:
            captured = _capture_graphs(
                ca_comm,
                gpu_input,
                graph_count=args.graphs,
                calls_per_graph=args.calls_per_graph,
                cpu_group=cpu_group,
            )
            for iteration in range(1, args.iterations + 1):
                graph_index = (iteration - 1) % len(captured)
                graph, static_inputs, static_outputs = captured[graph_index]
                graph.replay()
                torch.cuda.synchronize()

                local_failed = False
                first_failure: tuple[int, dict[str, Any]] | None = None
                for call_index, output in enumerate(static_outputs):
                    comparison = _compare(
                        output, reference, atol=args.atol, rtol=args.rtol
                    )
                    if not (comparison["finite"] and comparison["allclose"]):
                        local_failed = True
                        first_failure = (call_index, comparison)
                        _write_failure_dump(
                            output_dir,
                            rank,
                            phase="graph",
                            iteration=iteration,
                            graph_index=graph_index,
                            call_index=call_index,
                            input_tensor=static_inputs[call_index],
                            output_tensor=output,
                            reference=reference,
                            comparison=comparison,
                        )
                        failures.append(
                            {
                                "phase": "graph",
                                "iteration": iteration,
                                "graph_index": graph_index,
                                "call_index": call_index,
                                **comparison,
                            }
                        )
                        break

                if _collective_failure(cpu_group, local_failed):
                    if rank == 0:
                        print(
                            f"graph AITER vs RCCL: FAIL at iteration {iteration}; "
                            f"rank-local detail={first_failure}",
                            flush=True,
                        )
                    break
                if rank == 0 and (
                    iteration == 1
                    or iteration == args.iterations
                    or iteration % args.progress_every == 0
                ):
                    print(
                        f"graph replay progress: {iteration}/{args.iterations}",
                        flush=True,
                    )

            if rank == 0 and not failures:
                print(
                    f"graph AITER vs RCCL: PASS ({args.iterations} replays, "
                    f"{args.graphs} graph(s), {args.calls_per_graph} call(s)/graph)",
                    flush=True,
                )

        local_failed = bool(failures)
        global_failed = _collective_failure(cpu_group, local_failed)
        all_failures: list[Any] = [None] * world_size
        dist.all_gather_object(all_failures, failures, group=cpu_group)
        summary["status"] = "failed" if global_failed else "passed"
        summary["failures_by_rank"] = all_failures

        if rank == 0:
            with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
            print(f"summary: {output_dir / 'summary.json'}", flush=True)
        dist.barrier(group=cpu_group)
        return 2 if global_failed else 0
    finally:
        torch.cuda.synchronize()
        ca_comm.close()
        destroy_model_parallel()
        destroy_distributed_environment()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, default=8)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--input-dir", type=Path)
    input_group.add_argument(
        "--input-file",
        type=Path,
        help="load one captured tensor on every rank",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--shape", type=_parse_shape, default=(1, 4096))
    parser.add_argument(
        "--dtype", choices=("auto", *DTYPES), default="bfloat16"
    )
    parser.add_argument("--seed", type=int, default=285943252)
    parser.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--eager-iterations", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--graphs", type=int, default=1)
    parser.add_argument("--calls-per-graph", type=int, default=1)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--atol", type=float, default=0.125)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--dump-inputs", action="store_true")
    args = parser.parse_args()

    for name in (
        "world_size",
        "warmup",
        "eager_iterations",
        "iterations",
        "graphs",
        "calls_per_graph",
        "progress_every",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.atol < 0 or args.rtol < 0:
        parser.error("--atol and --rtol must be non-negative")
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"--input-dir is not a directory: {args.input_dir}")
    if args.input_file is not None and not args.input_file.is_file():
        parser.error(f"--input-file is not a file: {args.input_file}")
    if (
        args.input_dir is not None or args.input_file is not None
    ) and args.dtype == "auto":
        # Shape still defaults to the observed boundary.  Let exact captures
        # opt out of that check explicitly with --shape matching their data.
        pass

    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        parser.error("launch with torchrun; use run_allreduce_repro.sh")
    return _run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        rank = os.environ.get("RANK", "?")
        print(f"rank {rank} fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
