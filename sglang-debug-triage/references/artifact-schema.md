# Artifact schema

## Contents

1. Run layout
2. Configuration
3. Snapshot policy
4. Summary
5. Core capture
6. Tensor pairs
7. Manifest

Each launcher or workload-running tool creates one non-overwriting run.
Configuration helpers such as `configure_request_capture.py` attach an optional
receipt to the existing server run instead of creating a second run:

```text
artifacts/<run-id>/
├── config.json
├── summary.json
├── manifest.json
├── server/
├── client/
│   └── round-NNNN/        # repeated pressure runs, when requested
├── crash_snapshot/
├── probes/
├── tensors/
└── core_dump/
    ├── gpu/
    ├── host/
    └── analysis/
```

## 1. Run layout

Use a UTC run ID such as `20260804T063921Z-aiter-allreduce`. Reject an existing
directory rather than merging with or overwriting a prior experiment.

## 2. Configuration

Record:

- `schema_version`, `run_id`, tool name, and creation time.
- Tool-owned arguments and the forwarded native SGLang arguments.
- Relevant environment variables with credentials redacted.
- Host, GPU, ROCm, PyTorch, SGLang, and AITER versions when available.
- Input paths, sizes, mtimes, and SHA-256 values.
- Loaded shared-object paths and SHA-256 values for source-fix validation.

Redact values associated with API keys, authorization, cookies, credentials,
passwords, secrets, and tokens. Avoid recording raw prompts and completions.

## 3. Snapshot policy

Default to a reference record at `crash_snapshot/source.json` containing the
absolute source path, size, mtime, and SHA-256. Mark its mode as `referenced`.
Only `--copy-snapshot` may create `crash_snapshot/snapshot.pkl`; mark that mode
as `copied` and include the copied relative path.

## 4. Summary

Use one of these status values:

```text
passed
failed
inconclusive
interrupted
dry-run
```

Include the exit code, completion time, request/comparison counts, first
failure, finite-check result, and relevant metrics. Write or update the summary
on failure whenever possible. For a positive bug reproducer, define clearly
whether `passed` means “the bug was captured as expected” or “the request was
healthy.”

For pressure rounds, write aggregate counts to top-level `summary.json` and
store each native result, log, and validation summary under
`client/round-NNNN/`. Preserve the unchanged native argv in `config.json`.

## 5. Core capture

For a host-core transaction, store these files under `core_dump/host/`:

```text
core_pattern.before
core_pattern.active
core_pattern.after
core_pattern.path
core_pattern.restore_status
core_pattern.history.jsonl
core.<pid>
```

Store GPU cores as `core_dump/gpu/gpucore.<pid>.gpu`. Record requested capture
types, non-empty and empty core counts, paired PIDs, server exit code, stability
status, and core-pattern restoration status in `summary.json`. Empty or
unstable files are not successful evidence. For paired capture, `passed`
requires at least one PID with a non-empty file in both host and GPU sets.

## 6. Tensor pairs

Store each tensor with adjacent metadata:

```text
tensors/rank0.pt
tensors/rank0.json
```

Record rank, shape, stride, dtype, finite/NaN/Inf counts, request hash/index,
collective call index, selector, eager/graph context, graph ID, replay offset,
stream information when available, registered-buffer state, and tensor hash.
Load trusted tensor payloads with `torch.load(..., weights_only=True)` when the
installed PyTorch supports it.

## 7. Manifest

List each artifact's relative path, role, size, mtime, hash status, and SHA-256
when computed. Core-capture runs may set a size limit to avoid rereading a
hundreds-of-gigabytes core merely to generate the manifest. Mark those entries
with `hash_status: skipped_size_limit` and `sha256: null`; never imply that
metadata is a content hash. An unstable run uses a zero-byte limit, so consult
`manifest_hash_mode` and `core_settle_exit` in `summary.json` to distinguish
that safety fallback from the configured size cap. Agent harnesses should read
`summary.json` and `manifest.json` before loading large logs, tensors, snapshots,
or cores.
