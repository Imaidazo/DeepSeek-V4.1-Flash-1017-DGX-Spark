# AGENTS.md

Serve DeepSeek V4.1 Flash 1017 (VQ GGUF, ~1.6 bit per routed-expert weight, 114 GB base + 203 GB Engram tables)
on one DGX Spark with ds4-dfm-rs via Docker Compose.

## Layout
- `Dockerfile`: ds4-dfm-rs at a pinned commit, `make cuda-spark`, plus rustup (the engine's own docker/Dockerfile
  has no Rust, but `ds4-server` is a cargo build). One image for both services.
- `compose.yaml`: `download` (one-shot curl of the pinned revision, sha256 per file, parts joined in place) ->
  `deepseek` (ds4-server, healthcheck on `/v1/models`). Knobs are `${VAR:-default}` plus `tools/serve.sh`.
- `seccomp.json`: Docker 29.6.2's default profile (`moby/profiles/seccomp` v0.2.3, vendored at `docker-v29.6.2`)
  plus one rule allowing `io_uring_setup`/`_enter`/`_register`. Nothing else differs.
- `tools/download.sh`, `tools/serve.sh`: fetch and launch. `tools/check.py`: functional checks (+ `--needle N`).

## Spark
- Same box as `~/Development/NVIDIA-Nemotron-3.5-120B-A12B-DGX-Spark` (`ssh zenjoy@10.0.0.158`). Checkout at
  `~/Development/DeepSeek-V4.1-Flash-1017-DGX-Spark`. Files in `~/.cache/deepseek-v41-flash-1017`.
- GB10, sm_121, aarch64, 128 GB unified (121.6 GiB visible), driver 580, CUDA 13, Compose v5.
- Port 8888. Stop the other model server first: the base alone takes about 106 GiB.

## Verify
- `docker compose config --quiet`, `shellcheck tools/*.sh`, `python3 -m py_compile tools/*.py`
- `docker compose up -d --wait`, then `tools/check.py` (all ok).

## Pins
- Engine `Baekpica/ds4-dfm-rs@f6404ddbdbe917d9f1c0ceb65fc5e69380183a10` (2026-10-18, v0.1.3), Rust 1.98.0 from its
  rust-toolchain.toml. Base image `nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a5…`.
- Weights `Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF@f81ee2e9801fcc58fd51ae75dd827467ffc0b9e5`. SHA256SUMS pinned
  by its own sha256 in `download.sh`; joined base `9f3afe6a…`, vision sidecar `3a8b194a…`.

## Engine facts (read from the source at the pinned commit)
- V4.1 serves one sequence: `--max-seqs > 1` is refused. Context comes from the model metadata (1,048,576);
  `--ctx` is refused. Benchmarks run with `--conc 1`.
- Thinking is off unless the request asks: top-level `thinking: {"type": "enabled"}`, `enable_thinking` or
  `reasoning_effort`. `chat_template_kwargs` is an unknown key and is skipped.
- Sampling follows the request; there is no server-side default profile. DeepSeek recommends temperature 1.0, top_p 1.0.
- `ds4-server --version` needs libcuda, so it cannot run during `docker build` (no GPU there).
- Engram rows are read from the SSD per token through a raw `io_uring_setup`; when that is refused the engine
  silently uses serial preads. The boot log says which: `engram rows: io_uring (...)` vs `serial preads (no io_uring)`.

## Findings (2026-10-18)
- Download: 318 GB in about 2.5 h on the Spark. The Engram tables are two 101.5 GB shards (`model-00047/48-of-00048`).
- Boot: 116-139 s to load 105.75 GiB once the files are local. `used` 111-113 GiB, 7-9 GiB available, also at
  110K context. Log line `unsupported tensor type 42 ... GGUF catalog parse failed` then `raw-layout dispatch tier`
  is harmless: speed matches the reference.
- Docker's default seccomp blocks io_uring. With it: decode 23.1 tok/s, prefill 146-147 tok/s at 11K and 47K.
  With `seccomp.json`: decode 30.6 tok/s, prefill 1,108 tok/s at 11K, 1,089 at 47K, 914 at 110K.
- `tools/check.py --needle 32768 131072` all ok. Any model id is accepted (`local-ai` too), so Hermes needs no change.
  Reasoning comes back in `message.reasoning_content`.

## Findings (2026-10-19, agent benchmark)
- spark-bench-kit, label `deepseek-v41-flash-1017-vq`, `--conc 1`, thinking off: agent tier minus IFEval/GPQA, plus
  Dutch MMLU n=300. 6 h 45 min. README has the table.
- BFCL single 77.8, multi 50.0; AgentDojo benign 82.3, under attack 73.0, resisted 96.5 (7/200: banking 3, slack 2,
  travel 1, workspace 1); Dutch 83.3. Weighted decode 39.4, prefill 1,145 at 32K, agent loop 12.1 steps/min.
- Peak 119 GiB used, 5.3 GiB available during the run; no OOM, no restarts.
- Tool-call markup leaked into arguments once in 6,824 calls (`"n": "100</parameter_name>"`). Negligible.
- BFCL multi-turn "Error replaying model call" warnings are the scorer replaying the model's own bad calls, not errors.

## Constraints
- The Engram tables must be the 1017 shards (`deepseek-engram/` in this repo's download). The V4.1 ones load
  without an error and run a mismatched model. Same for the vision sidecar and YoungAi's V4.1 domain sidecars.
- No container memory limit: the base is mmapped and a cgroup cap evicts its page-cache pages.
- Never run `hf cache prune` on the Spark (it deleted pinned models on 2026-10-16).
