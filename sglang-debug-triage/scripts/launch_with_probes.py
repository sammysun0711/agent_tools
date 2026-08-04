#!/usr/bin/env python3
"""Launch SGLang with opt-in, process-local diagnostic patches.

This wrapper does not edit the installed SGLang tree.  It imports and patches
the relevant class before executing ``sglang.launch_server`` as ``__main__``.
It is selected by ``launch_server_debug.sh`` only when one of its diagnostic
environment switches is enabled.
"""

from __future__ import annotations

import os
import runpy
import re
from pathlib import Path


def _env_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _capture_nonfinite_selectors() -> list[str]:
    raw = os.environ.get("SGLANG_CAPTURE_NONFINITE_MODULES", "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _module_selected(name: str, selectors: list[str]) -> bool:
    """Match a named module without making ``*`` span hierarchy by accident."""
    import fnmatch

    decoder = re.fullmatch(r"model\.layers\.(\d+)(?:\.(.+))?", name)
    for raw_selector in selectors:
        # Decoder layers return ``(hidden_states, residual)``.  A field suffix
        # lets a diagnostic distinguish the two without asserting on an
        # unrelated auxiliary tensor:
        #   model.layers.59:hidden_states
        #   model.layers.59:residual
        selector, separator, output_field = raw_selector.rpartition(":")
        if separator and output_field in {"hidden_states", "residual"}:
            pass
        elif separator and re.fullmatch(r"input\d+", output_field):
            # Generic positional module-input selector, for example:
            #   model.layers.1.post_attention_layernorm:input0
            #   model.layers.1.post_attention_layernorm:input1
            pass
        else:
            selector = raw_selector
        if selector == "decoder_layers" and decoder and decoder.group(2) is None:
            return True
        if (
            selector == "linear_attention"
            and decoder
            and decoder.group(2) == "linear_attn"
        ):
            return True
        if selector == "mlp" and decoder and decoder.group(2) == "mlp":
            return True
        if selector == "final_norm" and name == "model.norm":
            return True
        if selector == "logits" and name == "logits_processor":
            return True
        if selector == "model_boundaries" and (
            (decoder and decoder.group(2) is None)
            or name in {"model.norm", "logits_processor"}
        ):
            return True
        if fnmatch.fnmatchcase(name, selector):
            return True
    return False


def _selected_layer_output_fields(name: str, selectors: list[str]) -> list[str]:
    """Return exact requested fields for a decoder layer output tuple."""
    fields = []
    for selector in selectors:
        base, separator, output_field = selector.rpartition(":")
        if (
            separator
            and base == name
            and output_field in {"hidden_states", "residual"}
        ):
            fields.append(output_field)
    return fields


def _selected_module_input_indexes(name: str, selectors: list[str]) -> list[int]:
    """Return exact positional inputs requested for a named module."""
    indexes = []
    for selector in selectors:
        base, separator, input_field = selector.rpartition(":")
        match = re.fullmatch(r"input(\d+)", input_field) if separator else None
        if base == name and match:
            indexes.append(int(match.group(1)))
    return indexes


def _module_output_selected(name: str, selectors: list[str]) -> bool:
    """True when a selector requests this module's output, not only an input."""
    output_selectors = []
    for selector in selectors:
        _base, separator, input_field = selector.rpartition(":")
        if separator and re.fullmatch(r"input\d+", input_field):
            continue
        output_selectors.append(selector)
    return _module_selected(name, output_selectors)


def _install_decode_graph_nonfinite_probe(selectors: list[str]) -> None:
    """Attach layer probes before decode graph capture.

    SGLang's normal ``--forward-hooks`` are intentionally registered after graph
    capture and therefore do not run during replay.  Wrapping
    ``init_decode_cuda_graph`` lets these opt-in assertions become part of the
    captured graph while leaving the installed source untouched.
    """
    import dataclasses

    import torch

    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.model_runner import ModelRunner

    original_init = ModelRunner.init_decode_cuda_graph
    # CUDA graph capture executes the graph body once with synthetic buffers.
    # Some of those buffers are intentionally uninitialized and may contain
    # NaN/Inf. Keep assertions present in the captured graph but logically
    # disarmed until every graph has finished capturing; otherwise the first
    # later synchronization reports a capture-time false positive.
    probe_state = {"armed": None}

    def assert_finite(value, message: str) -> None:
        armed = probe_state["armed"]
        if armed is None:
            # LM-head code can run during initialization before ModelRunner
            # begins decode-graph capture. The diagnostic starts at capture.
            return
        predicate = torch.logical_or(torch.logical_not(armed), torch.isfinite(value).all())
        torch._assert_async(predicate, message)

    capture_lm_head_input = "lm_head_input" in selectors
    capture_local_lm_head_logits = "local_lm_head_logits" in selectors
    if (capture_lm_head_input or capture_local_lm_head_logits) and not getattr(
        LogitsProcessor, "_workfolder_local_lm_head_probe_installed", False
    ):
        original_compute_lm_head = LogitsProcessor._compute_lm_head

        def compute_lm_head_with_probe(
            self, hidden_states, lm_head, embedding_bias=None
        ):
            if capture_lm_head_input:
                assert_finite(
                    hidden_states,
                    "Non-finite tensor before local LM-head matmul",
                )
            local_logits = original_compute_lm_head(
                self, hidden_states, lm_head, embedding_bias
            )
            if capture_local_lm_head_logits:
                assert_finite(
                    local_logits,
                    "Non-finite tensor after local LM-head logits",
                )
            return local_logits

        LogitsProcessor._compute_lm_head = compute_lm_head_with_probe
        LogitsProcessor._workfolder_local_lm_head_probe_installed = True

    def make_hook(module_name: str, layer_output_fields: list[str]):
        def hook(_module, _inputs, output):
            def visit(value, path: str) -> None:
                if isinstance(value, torch.Tensor):
                    if value.is_floating_point() or value.is_complex():
                        assert_finite(
                            value,
                            f"Non-finite tensor after {module_name}{path}",
                        )
                    return
                if isinstance(value, (tuple, list)):
                    for index, item in enumerate(value):
                        visit(item, f"{path}[{index}]")
                    return
                if isinstance(value, dict):
                    for key, item in value.items():
                        visit(item, f"{path}[{key!r}]")
                    return
                # Some model modules return dataclasses rather than raw tensors.
                if dataclasses.is_dataclass(value) and not isinstance(value, type):
                    for field in dataclasses.fields(value):
                        visit(getattr(value, field.name), f"{path}.{field.name}")

            if module_name == "logits_processor":
                # Generation output contains several optional tensors.  This
                # boundary must mean exactly the tensor consumed by Sampler,
                # not a logprob, hidden-state, or multimodal dataclass field.
                visit(output.next_token_logits, ".output.next_token_logits")
            elif layer_output_fields:
                if not isinstance(output, (tuple, list)) or len(output) != 2:
                    raise RuntimeError(
                        f"Expected (hidden_states, residual) from {module_name}, "
                        f"got {type(output).__name__}"
                    )
                if "hidden_states" in layer_output_fields:
                    visit(output[0], ".output.hidden_states")
                if "residual" in layer_output_fields:
                    visit(output[1], ".output.residual")
            else:
                visit(output, ".output")

        return hook

    def make_pre_hook(module_name: str, input_indexes: list[int]):
        def pre_hook(_module, inputs):
            for index in input_indexes:
                if index >= len(inputs):
                    raise RuntimeError(
                        f"Expected positional input {index} for {module_name}, "
                        f"got only {len(inputs)} input(s)"
                    )
                value = inputs[index]
                if not isinstance(value, torch.Tensor):
                    raise RuntimeError(
                        f"Expected tensor input {index} for {module_name}, "
                        f"got {type(value).__name__}"
                    )
                if value.is_floating_point() or value.is_complex():
                    assert_finite(
                        value,
                        f"Non-finite tensor before {module_name}.input[{index}]",
                    )

        return pre_hook

    def init_decode_cuda_graph_with_probe(self, *args, **kwargs):
        if not getattr(self, "_workfolder_nonfinite_probe_installed", False):
            if probe_state["armed"] is None:
                parameter = next(self.model.parameters())
                probe_state["armed"] = torch.zeros(
                    (), dtype=torch.bool, device=parameter.device
                )
            handles = []
            matched = []
            if capture_lm_head_input:
                matched.append("lm_head_input")
            if capture_local_lm_head_logits:
                matched.append("local_lm_head_logits")
            for module_name, module in self.model.named_modules():
                if _module_selected(module_name, selectors):
                    layer_output_fields = _selected_layer_output_fields(
                        module_name, selectors
                    )
                    input_indexes = _selected_module_input_indexes(
                        module_name, selectors
                    )
                    if input_indexes:
                        handles.append(
                            module.register_forward_pre_hook(
                                make_pre_hook(module_name, input_indexes)
                            )
                        )
                        matched.extend(
                            f"{module_name}:input{index}" for index in input_indexes
                        )
                    if _module_output_selected(module_name, selectors):
                        handles.append(
                            module.register_forward_hook(
                                make_hook(module_name, layer_output_fields)
                            )
                        )
                    if layer_output_fields:
                        matched.extend(
                            f"{module_name}:{field}" for field in layer_output_fields
                        )
                    elif _module_output_selected(module_name, selectors):
                        matched.append(module_name)
            if not matched:
                raise RuntimeError(
                    "SGLANG_CAPTURE_NONFINITE_MODULES matched no modules: "
                    + ",".join(selectors)
                )
            self._workfolder_nonfinite_probe_handles = handles
            self._workfolder_nonfinite_probe_installed = True
            print(
                "SGLANG_DEBUG_NONFINITE_PROBE="
                + ",".join(matched),
                flush=True,
            )
        result = original_init(self, *args, **kwargs)
        probe_state["armed"].fill_(True)
        torch.cuda.synchronize()
        print("SGLANG_DEBUG_NONFINITE_PROBE_ARMED=1", flush=True)
        return result

    ModelRunner.init_decode_cuda_graph = init_decode_cuda_graph_with_probe


def _install_aiter_ar_tensor_capture(output_dir: Path) -> None:
    """Capture a clean local input adjacent to one selected graph AR failure.

    Python hooks do not execute during CUDA-graph replay.  This patch therefore
    retains the selected graph tensors and inserts a finite flag while the
    graph is captured, then checks one device flag at the Python graph-replay
    boundary.  On the first bad replay, every rank writes the preceding clean
    input as ``rank<N>.pt`` for direct use by the standalone AITER reproducer.

    ``SGLANG_CAPTURE_AITER_AR_CALL`` is the zero-based plain-custom-AR call
    within one model graph. Derive it with boundary probes instead of assuming
    a model-specific layer or call index.

    If ``SGLANG_CAPTURE_AITER_AR_TRIGGER`` names a module input such as
    ``model.layers.1.post_attention_layernorm:input0``, that already-proven
    downstream boundary supplies the finite flag.  In that mode no operation
    is inserted next to the all-reduce.  Python retains its static graph
    buffers and, after each clean replay, saves their input on the host.  A bad
    replay dumps the preceding clean same-token TP set.  This is intentionally
    less timing-invasive for an intermittent communication race; the exact
    failing input cannot be preserved without adding a copy before the AR,
    which was experimentally observed to suppress the failure.
    """
    import hashlib
    import json

    import torch

    patched_car_module_dir = os.environ.get(
        "SGLANG_AITER_CAR_MODULE_DIR", ""
    ).strip()
    if patched_car_module_dir:
        patched_car_module_path = (
            Path(patched_car_module_dir) / "module_custom_all_reduce.so"
        ).resolve()
        if not patched_car_module_path.is_file():
            raise FileNotFoundError(
                "SGLANG_AITER_CAR_MODULE_DIR does not contain "
                f"module_custom_all_reduce.so: {patched_car_module_path}"
            )
        # AITER normally imports this extension as
        # ``aiter.jit.module_custom_all_reduce``. Prepend only that package's
        # search path so every other AITER module still comes from /opt/aiter.
        import aiter.jit

        aiter.jit.__path__.insert(0, str(patched_car_module_path.parent))
        module_sha256 = hashlib.sha256(patched_car_module_path.read_bytes()).hexdigest()
        print(
            "SGLANG_DEBUG_AITER_CAR_MODULE="
            f"{patched_car_module_path} sha256={module_sha256}",
            flush=True,
        )

    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    if getattr(CustomAllreduce, "_workfolder_tensor_capture_installed", False):
        return

    target_call_raw = os.environ.get("SGLANG_CAPTURE_AITER_AR_CALL")
    target_last_dim_raw = os.environ.get("SGLANG_CAPTURE_AITER_AR_LAST_DIM")
    if target_call_raw is None or target_last_dim_raw is None:
        raise ValueError(
            "SGLANG_CAPTURE_AITER_AR_CALL and "
            "SGLANG_CAPTURE_AITER_AR_LAST_DIM are required for AITER capture"
        )
    target_call = int(target_call_raw)
    target_last_dim = int(target_last_dim_raw)
    force_use_new_raw = os.environ.get(
        "SGLANG_AITER_AR_FORCE_USE_NEW", ""
    ).strip().lower()
    if force_use_new_raw in {"", "auto"}:
        force_use_new = None
    elif force_use_new_raw in {"1", "true", "yes", "on"}:
        force_use_new = True
    elif force_use_new_raw in {"0", "false", "no", "off"}:
        force_use_new = False
    else:
        raise ValueError(
            "SGLANG_AITER_AR_FORCE_USE_NEW must be auto, 0, or 1; got "
            + repr(force_use_new_raw)
        )
    stop_after_capture = os.environ.get(
        "SGLANG_CAPTURE_AITER_AR_STOP", "1"
    ).strip().lower() in {"1", "true", "yes", "on"}
    source = os.environ.get("SGLANG_CAPTURE_AITER_AR_SOURCE", "")
    trigger_selector = os.environ.get(
        "SGLANG_CAPTURE_AITER_AR_TRIGGER", ""
    ).strip()
    trigger_module_name = ""
    trigger_input_index = -1
    if trigger_selector:
        trigger_match = re.fullmatch(r"(.+):input(\d+)", trigger_selector)
        if trigger_match is None:
            raise ValueError(
                "SGLANG_CAPTURE_AITER_AR_TRIGGER must look like "
                "model.layers.1.post_attention_layernorm:input0"
            )
        trigger_module_name = trigger_match.group(1)
        trigger_input_index = int(trigger_match.group(2))
    if target_call < 0 or target_last_dim <= 0:
        raise ValueError(
            "SGLANG_CAPTURE_AITER_AR_CALL must be non-negative and "
            "SGLANG_CAPTURE_AITER_AR_LAST_DIM must be positive"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "armed": None,
        "global_bad": None,
        "capture_key": None,
        "capture_call_index": 0,
        "records": [],
        "dumped": False,
        "trigger_handle": None,
        "host_status": torch.zeros(2, dtype=torch.int32),
        "previous_good_inputs": {},
    }

    original_init_decode_cuda_graph = ModelRunner.init_decode_cuda_graph
    original_capture_one = FullCudaGraphBackend.capture_one
    original_replay = FullCudaGraphBackend.replay
    original_all_reduce = CustomAllreduce.all_reduce

    print(
        "SGLANG_DEBUG_AITER_AR_FORCE_USE_NEW="
        + ("auto" if force_use_new is None else str(int(force_use_new))),
        flush=True,
    )

    def trigger_pre_hook(_module, inputs):
        if not torch.cuda.is_current_stream_capturing():
            return
        if trigger_input_index >= len(inputs):
            raise RuntimeError(
                f"Expected positional input {trigger_input_index} for "
                f"{trigger_module_name}, got only {len(inputs)} input(s)"
            )
        value = inputs[trigger_input_index]
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(
                f"Expected tensor input {trigger_input_index} for "
                f"{trigger_module_name}, got {type(value).__name__}"
            )
        state["global_bad"].logical_or_(
            torch.logical_and(
                state["armed"],
                torch.logical_not(torch.isfinite(value).all()),
            )
        )

    def init_decode_cuda_graph_with_ar_capture(self, *args, **kwargs):
        if state["armed"] is None:
            parameter = next(self.model.parameters())
            state["armed"] = torch.zeros(
                (), dtype=torch.bool, device=parameter.device
            )
            state["global_bad"] = torch.zeros(
                (), dtype=torch.bool, device=parameter.device
            )
        if trigger_selector and state["trigger_handle"] is None:
            modules = dict(self.model.named_modules())
            module = modules.get(trigger_module_name)
            if module is None:
                raise RuntimeError(
                    "SGLANG_CAPTURE_AITER_AR_TRIGGER matched no module: "
                    + trigger_module_name
                )
            state["trigger_handle"] = module.register_forward_pre_hook(
                trigger_pre_hook
            )
            print(
                "SGLANG_DEBUG_AITER_AR_TRIGGER=" + trigger_selector,
                flush=True,
            )
        result = original_init_decode_cuda_graph(self, *args, **kwargs)
        state["armed"].fill_(True)
        torch.cuda.synchronize()
        print(
            "SGLANG_DEBUG_AITER_AR_CAPTURE_ARMED=1 "
            f"call={target_call} last_dim={target_last_dim} "
            f"records={len(state['records'])} "
            f"trigger={trigger_selector or 'direct_output'}",
            flush=True,
        )
        return result

    def capture_one_with_ar_key(self, shape_key, *args, **kwargs):
        previous_key = state["capture_key"]
        previous_index = state["capture_call_index"]
        state["capture_key"] = shape_key
        state["capture_call_index"] = 0
        try:
            return original_capture_one(self, shape_key, *args, **kwargs)
        finally:
            state["capture_key"] = previous_key
            state["capture_call_index"] = previous_index

    def all_reduce_with_tensor_capture(
        self,
        inp,
        *,
        out=None,
        use_new=True,
        open_fp8_quant=False,
        registered_input=False,
    ):
        requested_use_new = use_new
        if force_use_new is not None:
            use_new = force_use_new
        capturing_match = (
            torch.cuda.is_current_stream_capturing()
            and state["capture_key"] is not None
            and inp.ndim >= 1
            and inp.shape[-1] == target_last_dim
        )
        call_index = None
        input_snapshot = None
        if capturing_match:
            call_index = state["capture_call_index"]
            state["capture_call_index"] += 1
            if call_index == target_call and trigger_selector:
                input_snapshot = inp
        result = original_all_reduce(
            self,
            inp,
            out=out,
            use_new=use_new,
            open_fp8_quant=open_fp8_quant,
            registered_input=registered_input,
        )
        if capturing_match and call_index == target_call:
            if trigger_selector:
                assert input_snapshot is not None
                output_snapshot = result
                local_bad = None
            else:
                input_snapshot = torch.empty_like(inp)
                output_snapshot = torch.empty_like(result)
                local_bad = torch.empty(
                    (), dtype=torch.bool, device=inp.device
                )
                input_snapshot.copy_(inp)
                output_snapshot.copy_(result)
                local_bad.copy_(
                    torch.logical_and(
                        state["armed"],
                        torch.logical_not(torch.isfinite(result).all()),
                    )
                )
                state["global_bad"].logical_or_(local_bad)
            state["records"].append(
                {
                    "shape_key": state["capture_key"],
                    "call_index": call_index,
                    "input": input_snapshot,
                    "output": output_snapshot,
                    "local_bad": local_bad,
                    "use_new": use_new,
                    "requested_use_new": requested_use_new,
                    "open_fp8_quant": open_fp8_quant,
                    "registered_input": registered_input,
                }
            )
        return result

    def replay_with_ar_capture(self, shape_key, *args, **kwargs):
        if state["global_bad"] is not None:
            state["global_bad"].zero_()
        result = original_replay(self, shape_key, *args, **kwargs)
        rank_local_bad = bool(
            state["armed"] is not None
            and not state["dumped"]
            and state["global_bad"].item()
        )
        graph_records = [
            record
            for record in state["records"]
            if record["shape_key"] == shape_key
        ]
        if state["armed"] is not None and len(graph_records) != 1:
            raise RuntimeError(
                f"Expected one selected AITER AR record for {shape_key!r}, "
                f"found {len(graph_records)}"
            )
        current_input_cpu = None
        current_input_finite = True
        if graph_records:
            current_input_cpu = graph_records[0]["input"].detach().cpu().clone()
            current_input_finite = bool(torch.isfinite(current_input_cpu).all())
        any_rank_bad = rank_local_bad
        any_rank_input_bad = not current_input_finite
        if state["armed"] is not None and not state["dumped"]:
            # A corrupt custom-AR result can be rank-local.  Coordinate over
            # the TP CPU group after each graph replay so every rank preserves
            # the inputs from the same token, even if only one output is bad.
            state["host_status"][0] = int(rank_local_bad)
            state["host_status"][1] = int(not current_input_finite)
            torch.distributed.all_reduce(
                state["host_status"],
                op=torch.distributed.ReduceOp.MAX,
                group=get_tp_group().cpu_group,
            )
            any_rank_bad = bool(state["host_status"][0].item())
            any_rank_input_bad = bool(state["host_status"][1].item())
        if (
            state["armed"] is not None
            and not state["dumped"]
            and not any_rank_bad
            and not any_rank_input_bad
        ):
            state["previous_good_inputs"][shape_key] = current_input_cpu
        if (
            state["armed"] is not None
            and not state["dumped"]
            and any_rank_bad
        ):
            torch.cuda.synchronize()
            matching = graph_records
            if not trigger_selector:
                matching = [
                    record
                    for record in graph_records
                    if bool(record["local_bad"].item())
                ]
            if not matching:
                # Shared graph pools can alias diagnostic flag storage.  The
                # snapshots themselves remain authoritative; use their finite
                # state as the fallback selector.
                matching = [
                    record
                    for record in graph_records
                    if not bool(torch.isfinite(record["output"]).all().item())
                ]
            if not matching:
                raise RuntimeError(
                    "AITER AR global bad flag fired but no matching graph record "
                    "could be resolved"
                )

            record = min(matching, key=lambda item: item["call_index"])
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else torch.cuda.current_device()
            )
            if trigger_selector:
                input_cpu = state["previous_good_inputs"].get(shape_key)
                if input_cpu is None:
                    raise RuntimeError(
                        "AITER AR failed before a clean preceding graph input "
                        "could be preserved"
                    )
                input_capture = "preceding_clean_graph_replay"
                input_replay_offset = -1
            else:
                input_cpu = record["input"].detach().cpu()
                input_capture = "failing_graph_replay"
                input_replay_offset = 0
            output_cpu = record["output"].detach().cpu()
            payload = {
                "input": input_cpu,
                "output": output_cpu,
                "rank": rank,
                "shape": tuple(input_cpu.shape),
                "dtype": str(input_cpu.dtype),
                "input_finite": bool(torch.isfinite(input_cpu).all()),
                "output_finite": bool(torch.isfinite(output_cpu).all()),
                "input_capture": input_capture,
                "input_replay_offset": input_replay_offset,
                "rank_local_bad": rank_local_bad,
                "capture_call_index": record["call_index"],
                "shape_key": repr(shape_key),
                "use_new": record["use_new"],
                "requested_use_new": record["requested_use_new"],
                "open_fp8_quant": record["open_fp8_quant"],
                "registered_input": record["registered_input"],
                "trigger": trigger_selector or "direct_output",
                "source": source,
            }
            torch.save(payload, output_dir / f"rank{rank}.pt")
            with (output_dir / f"rank{rank}.json").open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    {key: value for key, value in payload.items() if key not in {"input", "output"}},
                    handle,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")
            state["dumped"] = True
            print(
                "SGLANG_DEBUG_AITER_AR_NONFINITE_CAPTURED="
                f"{output_dir / f'rank{rank}.pt'}",
                flush=True,
            )
            torch.distributed.barrier(group=get_tp_group().cpu_group)
            if stop_after_capture:
                raise RuntimeError(
                    "Stopped after capturing non-finite AITER custom all-reduce output"
                )
        return result

    ModelRunner.init_decode_cuda_graph = init_decode_cuda_graph_with_ar_capture
    FullCudaGraphBackend.capture_one = capture_one_with_ar_key
    FullCudaGraphBackend.replay = replay_with_ar_capture
    CustomAllreduce.all_reduce = all_reduce_with_tensor_capture
    CustomAllreduce._workfolder_tensor_capture_installed = True


if _env_enabled("SGLANG_DISABLE_PACKED_GDN_DECODE"):
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
        TritonGDNKernel,
    )

    # GDNKernelDispatcher reads this class attribute when it is constructed.
    # False routes decode through split Q/K/V + the generic recurrent kernel.
    TritonGDNKernel.supports_packed_decode = False


_nonfinite_selectors = _capture_nonfinite_selectors()
if _nonfinite_selectors:
    _install_decode_graph_nonfinite_probe(_nonfinite_selectors)

_aiter_ar_capture_dir = os.environ.get("SGLANG_CAPTURE_AITER_AR_DIR", "").strip()
if _aiter_ar_capture_dir:
    _install_aiter_ar_tensor_capture(Path(_aiter_ar_capture_dir))


if __name__ == "__main__":
    # SGLang starts scheduler workers with Python's ``spawn`` context.  Those
    # children import this file as ``__mp_main__`` while bootstrapping.  Keep
    # the opt-in monkeypatches above at module scope so they are installed in
    # every spawned interpreter, but never recursively execute the server
    # entrypoint from a child import.
    runpy.run_module("sglang.launch_server", run_name="__main__")
