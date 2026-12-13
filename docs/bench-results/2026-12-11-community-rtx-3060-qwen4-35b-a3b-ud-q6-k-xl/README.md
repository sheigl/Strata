# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-11 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: 11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz (8 cores, 16 threads); installed RAM: 45.7 GiB; storage: sda EDILOCA ES106 500GB    sata; sdb KINGSTON SV300S37A240G sata; sdc CT480BX500SSD1         sata; sdd WDC WD3200AAKS-22SBA0  usb; sde WDC WD5000AAKS-22A7B0  usb
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.78, commit not a git checkout; engine 0.1.78
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=10.24, pcie=gen1 x4, pstate=P8, temp_c=39
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q6_k_xl
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 33.4 (30.7-35.8) | 1.11 (0.97-1.23) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1264.1 (1031.4-1286.2) | not measured | 3.21 (3.15-3.94) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1459.5 (1444.2-1473.7) | not measured | 11.04 (10.93-11.15) |
| agent session, follow-up turns | 15591 (15590-15633) at the last turn | see below | up to 64 | 3 | see below | 34.9 (32.4-38.1) | 4.21 (3.14-8.42) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14822) new tokens of the files are read once); first turn (nothing cached) first token: 2.55 s (2.48-2.61). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 211.8 | 2.607 | 28.4 |
| 1 | 5688 | 559 | 5129 | 611.3 | 8.422 | 33.1 |
| 2 | 7222 | 5751 | 1471 | 384.9 | 3.859 | 33.5 |
| 3 | 10517 | 7285 | 3232 | 612.9 | 5.316 | 36.2 |
| 4 | 12649 | 10580 | 2069 | 495.9 | 4.213 | 36.7 |
| 5 | 15633 | 12707 | 2926 | 616.8 | 4.784 | 33.3 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 199 s.
