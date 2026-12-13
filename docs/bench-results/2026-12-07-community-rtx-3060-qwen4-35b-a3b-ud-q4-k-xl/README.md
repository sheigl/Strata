# Community benchmark on NVIDIA GeForce RTX 3060

Measured on 2026-12-07 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 3060, 12 GiB VRAM
- CPU: AMD Ryzen 7 1700 Eight-Core Processor (8 cores, 16 threads); installed RAM: 46.0 GiB; storage: sda EDILOCA ES106 500GB    sata; sdb WDC WD5000AAKS-22A7B0  usb; sdc ST3400820AS            usb; sdd Storage Device         usb; sde KINGSTON SV300S37A240G sata; sdf WDC WD3200AAKS-22SBA0  sata; sdg USB SD Reader          usb; sdh USB CF Reader          usb; sdi USB SM Reader          usb; sdj USB MS Reader          usb; sr0 ATAPI iHAS124 Y        sata
- OS: Linux 7.0.0-44-generic; GPU driver: 595.99.02; CUDA (driver supports up to): 13.2
- Strata: project 0.1.74, commit not a git checkout; engine 0.1.74
- GPU detail (after the run, near idle): power_limit_w=170.00, power_draw_w=146.18, pcie=gen3 x16, pstate=P2, temp_c=72
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: qwen4-35b-a3b-ud-q4_k_xl
- Context: 262144 tokens; parallel slots: 1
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
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 72.6 (68.2-83.1) | 0.65 (0.57-0.84) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1426.3 (1409.5-1431.8) | not measured | 2.85 (2.83-2.88) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 1523.2 (1522.3-1525.9) | not measured | 10.58 (10.56-10.59) |
| agent session, follow-up turns | 15592 (15583-15597) at the last turn | see below | up to 64 | 3 | see below | 87.4 (77.0-102.0) | 2.35 (1.45-4.59) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 71.3 % (71.3-71.3); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14819 (14819-14820) new tokens of the files are read once); first turn (nothing cached) first token: 1.23 s (1.20-2.56). Corpus: `repo_docs` (bd4a903bb128) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 215.8 | 2.561 | 74.0 |
| 1 | 5688 | 559 | 5129 | 1125.2 | 4.593 | 87.9 |
| 2 | 7212 | 5742 | 1470 | 889.9 | 1.679 | 83.4 |
| 3 | 10507 | 7275 | 3232 | 1218.6 | 2.687 | 78.1 |
| 4 | 12625 | 10557 | 2068 | 846.5 | 2.482 | 90.6 |
| 5 | 15597 | 12671 | 2926 | 1111.0 | 2.666 | 86.2 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 116 s.
