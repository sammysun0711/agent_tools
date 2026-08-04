# CUDA Graph probes

## Capture and replay are different phases

Register graph-resident probes before graph capture so their operations become
part of replay. SGLang hooks registered only after capture cannot observe
inside an already captured decode graph.

CUDA Graph capture executes the graph body once with synthetic buffers. Some
buffers may be intentionally uninitialized. A finite assertion active during
capture can observe meaningless NaN/Inf and surface asynchronously at the next
ordinary synchronization, making startup warmup look like the producer.

## Arm after capture

Embed an on-device arming flag in the captured predicate:

```python
predicate = (~armed) | torch.isfinite(value).all()
torch._assert_async(predicate, message)
```

Keep `armed=False` through every graph capture. Synchronize after capture, then
set `armed=True`. Record an explicit armed marker. Do not infer that the line
where an asynchronous assertion surfaces is the line that created the value.

## Select exact semantic tensors

Modules may return tuples or receive both a branch tensor and a residual. Use
selectors that identify exact fields or positional inputs, for example:

```text
model.layers.12:hidden_states
model.layers.12:residual
model.layers.1.post_attention_layernorm:input0
```

Confirm the selector matched on every expected rank. A broad hook that visits
an unrelated tuple element can localize the wrong path.

## Minimize timing perturbation

An immutable device-to-device copy immediately before a collective adds work
and ordering. For intermittent communication races, that can suppress the
failure. Prefer this sequence:

1. Detect corruption at a proven downstream graph boundary.
2. Retain references to the selected collective's static graph input.
3. After each clean replay, copy the static input to host.
4. When the downstream flag becomes bad, preserve the preceding clean per-rank
   input set and label `input_replay_offset=-1`.

This is not the exact failing input. State that limitation rather than claiming
bit-exact capture.

## Coordinate ranks

A corruption flag may appear first on one rank. Exchange a small status value
over the TP CPU group at the Python graph-replay boundary so all ranks preserve
the same neighboring replay and terminate together. Do not add a new GPU
collective beside the suspect GPU collective.

## Interpret standalone results correctly

Static-input graph replays may pass even when the real model graph fails. A
pass removes bad tensor values, basic shape, and simple registration pressure
as sufficient causes. It does not reproduce immediate graph-pool storage reuse,
cross-rank scheduling skew, or subsequent model operations.
