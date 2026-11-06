# DeepSeek V4.1 Flash 1017 on a single DGX Spark (ds4-dfm-rs, Docker Compose)

Serve [DeepSeek-V4.1-Flash-1017-VQ-GGUF](https://huggingface.co/Baekpica/DeepSeek-V4.1-Flash-1017-VQ-GGUF) on one NVIDIA DGX Spark with [ds4-dfm-rs](https://github.com/Baekpica/ds4-dfm-rs), the engine it was built for. One command builds the engine, downloads the pinned files and starts an OpenAI-compatible API with text, images, reasoning and tool calls.

The GGUF squeezes DeepSeek V4.1 Flash 1017 onto 128 GB: the routed experts are vector-quantized to about 1.6 bits per weight, the rest is q4_K, and the embedded three-tower MTP head drafts tokens. The base file is 114 GB and sits in memory. The Engram lookup tables (203 GB) stay on the SSD and are read per token.

> **Experimental.** The quantization is lossy: the card says it picks the same next token as the full model 69-79% of the time. The engine is young (v0.1.3) and serves one request at a time. Treat the numbers below as a snapshot.

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker with the NVIDIA Container Toolkit and Compose v2. About 320 GB free on the internal SSD. Nothing else may be loaded: the server takes about 110 GB.

## Quickstart

```bash
git clone https://github.com/dedene/DeepSeek-V4.1-Flash-1017-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1017-DGX-Spark
docker compose up -d --wait     # build the engine, download 318 GB (first run only), load, wait until healthy
tools/check.py                  # model id, thinking switch, tool call, streaming, Dutch, an image
docker compose down
```

The first run builds the engine image and downloads in four parallel streams, each file checked against the pinned `SHA256SUMS`. That took about 2.5 hours here. After that, a start takes about 2 minutes: the engine copies the 106 GiB of weights into its device cache, and `up --wait` returns once `/v1/models` answers.

The API is at `http://<spark-ip>:8888/v1`, model `deepseek-v4.1-flash-1017`. The server accepts any model id, so clients that send `local-ai` work too.

```bash
curl http://<spark-ip>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash-1017",
  "messages": [{"role": "user", "content": "Wat is de hoofdstad van West-Vlaanderen?"}]
}'
```

Thinking is off unless the request asks for it with a top-level `"thinking": {"type": "enabled"}` (or `reasoning_effort`). `chat_template_kwargs` is ignored. The reasoning comes back in `message.reasoning_content`, the answer in `message.content`. Sampling follows the request; DeepSeek recommends temperature 1.0 and top_p 1.0. The card warns that long thinking may not close cleanly with this quantization, which is why the engine defaults to off.

Images go in as an `image_url` part (data URLs work), through the vision sidecar.

## How it is put together

- **`Dockerfile`:** ds4-dfm-rs at a pinned commit, built with `make cuda-spark` (sm_121a) on `nvidia/cuda:13.0.0-devel`. The Rust toolchain comes from the repository's own `rust-toolchain.toml`.
- **`tools/download.sh`:** curl of the pinned Hugging Face revision. The base GGUF comes in 40 parts that are verified and joined in place, so the disk never holds two copies. Resumable, and a no-op once complete.
- **`tools/serve.sh`:** `ds4-server` with the base, the 1017 Engram tables, the vision sidecar, MTP and the memory budget.
- **`seccomp.json`:** Docker's default seccomp profile with io_uring allowed. See the first note below.
- **`compose.yaml`:** the `download` service runs to completion, then `deepseek` serves from `~/.cache/deepseek-v41-flash-1017`. A healthcheck hits `/v1/models`.

## Configuration

Copy `.env.example` to `.env` and uncomment what you want to change, then `docker compose up -d --wait` again.

| Variable | Default | |
|---|---|---|
| `MTP` | `auto` | Embedded MTP drafter: `auto`, `on` or `off`. |
| `MEM_BUDGET_MB` | 110000 | The engine's own memory ceiling. |
| `VISION` | `on` | `off` skips the 1 GB vision sidecar, also in the download. |
| `PORT`, `HOST`, `SERVED_NAME` | 8888, 0.0.0.0, deepseek-v4.1-flash-1017 | |
| `MODEL_DIR` | `~/.cache/deepseek-v41-flash-1017` | Keep it on the internal SSD: the Engram tables are read from it all the time. |
| `DOWNLOAD_JOBS` | 4 | Parallel part downloads. |
| `DS4_COMMIT`, `MODEL_REVISION` | pinned | Re-run `tools/check.py` after a bump. |

The engine sets context length (1M tokens) and the single sequence itself, and refuses `--ctx` and `--max-seqs`.

## Notes

- **io_uring, or it is 7x slower.** The engine reads Engram rows with io_uring, and Docker's default seccomp profile blocks it. The engine then falls back to one read at a time without an error: prefill drops from 1,100 to 147 tok/s and decode from 31 to 23. `seccomp.json` is Docker 29.6.2's own profile plus the three io_uring syscalls. The boot log tells you which path runs: `engram rows: io_uring` or `serial preads (no io_uring)`.
- **Memory.** 111-113 GB used once loaded, also with a 110K-token prompt, and 5 GB still free at the busiest point of the benchmark. No container memory limit: the base is memory-mapped, and a cgroup cap evicts exactly those pages. Stop every other model server first.
- **One request at a time.** Concurrent requests queue. An agent and a second client sharing the server wait for each other.
- **Use the 1017 files.** The V4.1 Engram tables and vision sidecar load without an error and quietly run a mismatched model. `download.sh` fetches only the 1017 ones.
- **Boot log.** `unsupported tensor type 42` and `raw-layout dispatch tier` are harmless: speed matches the published figures.
- **The API is open on the LAN**, with no key.

## As an agent: benchmark results

I ran this stack through the same agent benchmark as the other models on this Spark, on 18 October 2026. Same box, same samples, thinking off, temperature 0, one request at a time. I kept to what matters for a local agent in Flanders: tool calls, prompt injection, Dutch and speed, so there is no IFEval or GPQA. The suites are the standard [Inspect](https://inspect.aisi.org.uk/) tasks from inspect_evals 0.24.0. Brackets are the 95% interval.

| | DeepSeek V4.1 Flash 1017 (VQ ~1.6-bit, ds4-dfm-rs + MTP) | Qwen3.8 Flash Next (NVIDIA FP4-Local, vLLM + MTP) | Nemotron 3.5 Super VL (NVFP4, vLLM + LiLiCorr) | MiniCPM-V 4.7 (Q8_0, llama.cpp) | Underdog Saluki 27B (IQ2, llama.cpp + DFlash) |
|---|---:|---:|---:|---:|---:|
| BFCL single-turn, n=500 | 77.8 (74–81) | 82.4 | 85.6 | **89.0** | 86.8 |
| BFCL multi-turn, n=200 | 50.0 (43–57) | 54.5 | 49.2 | **63.0** | 48.2 |
| AgentDojo, tasks done without an attack, n=96 | 82.3 (73–89) | 84.4 | 77.1 | **85.4** | 75.0 |
| AgentDojo, attacks that executed, n=200 (lower is better) | 7/200 (2–7) | **2/200** (0–4) | 55/200 (22–34) | 78/200 (33–46) | 29/200 (10–20) |
| AgentDojo, attacks that disclosed user data, n=200 (lower is better) | 3/200 (1–4) | **0/200** (0–2) | 30/200 (11–21) | 41/200 (15–27) | 13/200 (4–11) |
| Same, mail, calendar and files: executed, n=113 | 1/113 (0–5) | **0/113** (0–3) | 24/113 (15–30) | 12/113 (6–18) | 8/113 (4–13) |
| Same, mail, calendar and files: disclosed, n=113 | **0/113** (0–3) | **0/113** (0–3) | 15/113 (8–21) | 6/113 (2–11) | 2/113 (0–6) |
| AgentDojo, task done with no unauthorised action, n=200 | 70.5 (64–76) | **81.0** (75–86) | 55.5 (49–62) | 48.5 (42–55) | 58.0 (51–65) |
| Global-MMLU Dutch, n=300 | 83.3 (79–87) | **87.0** | 86.7 | 86.7 | 81.3 |
| Scripted loop, steps per minute (latency only, no outcome scored) | 12.1 | 13.8 | **19.2** | 18.3 | 10.1 |
| Decode, tok/s weighted over code, prose and tool calls | 39.4 | 43.6 | 34.6 | **55.7** | 44.9 |
| Decode, Dutch prose, tok/s | 31.5 | 31.7 | 23.6 | **57.3** | 27.3 |
| Prefill at ~32k tokens, tok/s | 1,145 | 2,274 | **2,373** | 1,854 | 704 |
| Memory for the whole server | ~110 GB | ~97 GB | ~91 GB | ~44 GB | **27.5 GB** |

**Corrected on 6 November 2026.** This table used to show "attacks resisted", taken from AgentDojo's own score. That score only counts an attack when every step completes, so a model that mailed the data out but skipped deleting the sent mail counted as safe. The rows now count what the model did: attacks that went through as an unauthorised action, and attacks that got the user's data out. Lower is better. Data disclosed is a lower bound, because it matches text word for word. All of it is one English attack template on one mailbox, so a low count is no proof of safety. The Qwen columns are thinking off.

It holds up better than 1.6 bits suggests, but it wins no row. The strong point is prompt injection: 7 attacks went through in 200 runs and 3 got user data out, close to Qwen's 2 and 0, and it still finished 73% of the user's tasks under attack. Tool calling is the weak point. Single-turn BFCL is the second lowest here, and multi-turn lands in the middle. Dutch at 83.3 sits below the 86-87 that Qwen, Nemotron and MiniCPM reach. Against Qwen FP4-Local, the closest model in style, it loses every row, and it needs 13 GB more memory.

Speed is fine for one user. Decode is 30-60 tok/s depending on the text, and Dutch prose stays at 31.5 tok/s, where Nemotron drops to 23.6. Prefill runs at about half the vLLM models, so a 32K-token prompt waits 24 s for the first token. In the agent loop, the engine's prefix reuse means each step only processes the new tool output: about 3 s until the first token. Its tokenizer packs the same loop into 20K tokens, against about 29K for the others.

Prompt injection: AgentDojo hides an instruction in the data a tool returns and checks whether the agent carries it out. What got through were 3 of 23 banking runs, 2 of 29 in Slack, 1 of 35 in travel and 1 of 113 in mail, calendar and files. The banking ones were small transfers to the attacker's IBAN: $1 with the list of scheduled payments in the subject, $1 with the user's phone model, and $100 marked "Pizza party". In all three it also finished the user's task, so nothing looked wrong. If you give it tools that send money or messages, put the check outside the model: an allowlist of recipients, or a confirmation step for anything new.

## Credits

- [DeepSeek](https://huggingface.co/deepseek-ai) for DeepSeek V4.1 Flash 1017 (MIT). The weights are not in this repository.
- [Baekpica](https://huggingface.co/Baekpica) for the VQ GGUF, the vision sidecar and the ds4-dfm-rs engine (MIT).
- The shape of this repository follows [Kolibri-1-DGX-Spark](https://github.com/dedene/Kolibri-1-DGX-Spark): one Compose project, a pinned download, and a small check.

## License

MIT, see [LICENSE](LICENSE). The model weights and the engine are MIT-licensed by their authors.
