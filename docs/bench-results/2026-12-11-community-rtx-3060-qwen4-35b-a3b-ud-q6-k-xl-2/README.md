# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-11 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: 11th Gen Intel(R) Core(TM) i7-11700K @ 3.60GHz (8 cores, 16 threads); installed RAM: 45.7 GiB; storage: sda EDILOCA ES106 500GB    sata; sdb KINGSTON SV300S37A240G sata; sdc CT480BX500SSD1         sata; sdd WDC WD3200AAKS-22SBA0  usb; sde WDC WD5000AAKS-22A7B0  usb
- OS: Linux 7.0.0-48-generic; GPU driver: 595.112.07; CUDA (driver supports up to): 13.2
- Strata: project 0.1.78, commit not a git checkout; engine 0.1.78
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=10.52, pcie=gen1 x4, pstate=P8, temp_c=46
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 38.9 (12.4-48.9) | 1.03 (0.86-1.18) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 893.7 (817.8-902.5) | not measured | 4.53 (4.49-4.96) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 694.9 (480.4-823.7) | not measured | 23.19 (19.67-33.54) |
| agent session, follow-up turns | 15600 (15589-15624) at the last turn | see below | up to 64 | 3 | see below | 39.6 (35.8-46.0) | 6.35 (3.18-12.34) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 4 (4-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 2.52 s (2.46-4.25). Corpus: `repo_docs` (2b6bc69bda66) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 134.9 | 4.245 | 39.9 |
| 1 | 5702 | 573 | 5129 | 438.6 | 12.342 | 35.8 |
| 2 | 7229 | 5759 | 1470 | 359.6 | 4.201 | 37.9 |
| 3 | 10523 | 7293 | 3230 | 429.5 | 7.641 | 38.9 |
| 4 | 12648 | 10580 | 2068 | 200.3 | 10.405 | 41.0 |
| 5 | 15624 | 12698 | 2926 | 426.0 | 6.945 | 35.8 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 281 s.
