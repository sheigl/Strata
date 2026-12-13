# F8 — vision on the B580 configs, encoder on the CPU (2026-12-13)

User request 2026-12-13: "please add vision on cpu". Config-only story: no engine, server or
other code changed, and `git diff engine/ terminal/serve/` is empty; the configs under
`terminal/strata-*.json` are gitignored local files and llama-swap's own config was edited.
The tracked edits are the generated evidence index (`docs/bench-results/README.md`, written by
`tools/bench_results_index.py`, which its `--check` requires for a new folder) plus the
continuity files (`HANDOFF.md`, the plan's F8 lines).

## What was done

1. `terminal/strata-qwen4-q6-intel-1.json` (card 1) got the 3060 config's `vision` section
   verbatim — component `strata-vision` (0.1.74 CUDA build), `mmproj-BF16.gguf`, model
   `trunk40.gguf`, `gpu: false`, `max_tokens: 300`, `threads: 8` — and `--vision` in `args`
   and `args_written` (`artifacts/config-intel-1.diff`).
2. Card 1 was measured on :8111 (one B580 at a time; llama-swap stopped for RAM).
3. Only after steps 2–4 passed, the same block went to card 0
   (`strata-qwen4-q6-intel.json`) and card 2 (`-2.json`); all three vision blocks are
   byte-identical (`artifacts/config-intel.diff`, `artifacts/config-intel-2.diff`).
4. llama-swap entries `qwen4-b580-0/1/2` changed `in: [text]` → `in: [text, image]`
   (`artifacts/llamaswap-config.diff`; backup `~/.config/llama-swap/config.yaml.bak-vision-20261213-105033`).
   After the reload `/v1/models` reports `input_modalities: ["text","image"]` for all three.

## Does the CPU encoder work on the SYCL box

**Yes.** The engine's own first log line, with `--vision` on the SYCL engine and `gpu: false`:

```
strata-vision: own tower (qwen3vl_merger, 27 layers, width 1152) loaded in 0.7 s, on the CPU, 8 threads
```

(`artifacts/engine-intel-1-vision.log`; the encoder's stderr goes to the engine's log.)
The helper is the CUDA-linked component (`libcublas`/`libcudart` in the component dir), and it
loads and runs on this Intel box because without `--gpu` it never initialises CUDA. The encoder
process still resident on this box (same binary; the 3060 config's upstream server on :8108) has
no `--gpu` argument (`strata-vision --mmproj … --model … --threads 8 --max-tokens 300`) and
idles at `Threads: 1`, `VmRSS 1,073,360 kB` (~1.07 GB); that capture is
`artifacts/encoder-3060-proc.txt`. It is the 3060's encoder, not the B580 arm's (which was
gone), so it documents the process shape; the `8 threads` is the engine's own tower-load report
above and the helper's `--threads 8`. Nothing from the encoder appears in the B580's VRAM: it is
a CPU process that never initialises CUDA, and the GPU-side slot count moved by at most one
(below).

## Answers (semantic check, not bytes)

Image: `image-serving-110-color.png` (copy of `docs/terminal-previews/serving-110-color.png`).
Question: "Describe this image in two sentences; name any numbers or labels you can read."

**RTX 3060 baseline** (`qwen4-q6`, llama-swap :8080, `artifacts/base-image-3060.json`), 326 prompt
tokens, 31.8 tok/s decode, `finish_reason: length` at the 300-token reply cap:

> This image is a terminal-based "Strata Monitor" dashboard for STRATA Serving at
> http://127.0.0.1:8085, marked [LIVE], showing model "test-model READY" with stats like slots
> occupied 6/8, engine waiting 2, pre-admit 5, requested 8/effective 8, groups 4, wait limit …

**B580 card 1** (`qwen4-b580-1` config, :8111, `artifacts/b580-image-mt700.json`), 326 prompt
tokens, same content, reply raised to 700 tokens so the answer completes:

> This screenshot shows a terminal-based "Strata Monitor" dashboard for STRATA Serving at
> http://127.0.0.1:8085 marked [LIVE], with a top menu of "1 Overview, 2 Serving, 3 Requests,
> 4 Engine, 5 Hardware, 6 Logs" and a status block reading "Model test-model READY," "Slots
> occupied 6/8," "Engine waiting 2," "Pre-admit 5," "Requested 8 / effective 8 slots," "Groups 4,"
> "Wait limit 15.0s," "Oldest wait 2.0s," and "First engine token 1.234s." Below, a REQUEST FLOW
> panel … alongside a GPU SENSORS table for GPU 0–3 … and a footer noting "Occupied slots by
> group G0 2/2 G1 2/2 G2 2/2 G3 0/2" …

A second image request on the B580 (new conversation, "how many GPU sensors and what
temperatures", `artifacts/b580-image-gpu.json`) answered "Four GPU sensors … 60C (GPU 0), 61C
(GPU 1), 62C (GPU 2), 63C (GPU 3)", consistent with the first answer's "GPU 0–3, 60C–63C".
That is the semantic check: the image reaches the model, and both engines read nearly the same
strings from it. The agreement is not perfect, and the two direct card-1 answers are the strong
ones:

- **One shared misread.** The fixture's address is `http://127.0.0.1:8095` - 8095 is
  `server.py:9914`'s default - and **both** engines read it as "8085". The third digit is the
  `9` of the request id `r09`, not the `8` of `r08`.
- **The proxy answer adds two errors.** The llama-swap answer (`llamaswap-b580-1-image.json`)
  also invents `r12` (the picture shows r08–r11) and enumerates five tab names for six tabs. The two direct answers get
  both right: `r08–r11` and the footer `… G3 0/2`.

## What it costs (card 1, B580, 256K context, spec 3)

| arm | prompt tokens | prompt tok/s | decode tok/s | encoder CPU |
|---|---|---|---|---|
| 3060 image (cold) | 326 (288 image) | 160.5 | 31.8 | not measured (same component, CPU) |
| 3060 text (cold) | 38 | 52.9 | 33.0 | — |
| B580 image (cold, first ever) | 326 | 195.4 | 18.2* | 10.6 s CPU ≈ 1.4 s wall |
| B580 image (cold, later) | 328 | 164.2 | 36.1 | 0 (encoder cache hit) |
| B580 text (cold) | 38 | 37.1 | 39.8 | 0 (no image) |

\* first request after load, interpreted as a cold expert cache (see Limits); the two later
cold-prompt image requests decode at 36.1 and 32.7 tok/s. The encoder CPU/wall times were
measured this session; their raw `/proc` capture is not archived, because the B580 arm's encoder
process is gone.

- **Prefill**: 326 tokens in 1,668.7 ms vs 38 tokens in 1,025.1 ms for the same prompt without
  the image → ~644 ms for the 288 extra image tokens (~447 tok/s marginal). The 3060 pays more:
  326 tokens in 2,030.8 ms.
- **Encoder CPU**: one unique image cost 10.6 s of CPU across the 8 threads (~1.4 s wall, inside
  the 19.6 s first request) - measured this session with `/proc/<encoder>/stat` around the
  request, raw capture not archived. Repeats cost **0** by design, not by measurement: the
  server keys its embedding cache on the image's sha256 and returns before the encoder
  (`terminal/serve/server.py:3777`).
- **Slots / VRAM must not shrink**: the same config without `--vision`
  (`docs/bench-results/2026-12-13-sycl-b580-ssd-streaming`, four arms) had **2429 slots** and
  **697–698 MiB of VRAM free**; with vision: **2428 slots** and **685–697 MiB free** across the
  two full-size vision runs (10:45 direct, **685** MiB, `artifacts/engine-intel-1-vision.log:38`;
  10:54 through llama-swap, **697** MiB, `artifacts/engine-intel-1-vision-run2.log:39`). That is
  one slot, 0.04 % of the cache, and one vision run matched the no-vision free figure exactly. The 12 MiB
  is **not isolated**: the two vision runs differ from each other by that much and in
  `SYCL_UR_USE_LEVEL_ZERO_V2` (0 vs 1), and there is no VRAM instrument. The functional
  conclusion holds: vision costs at most one slot and no GPU compute memory.
- **Text path unchanged**: the same text-only prompt gives the same answer class as the 3060
  ("I don't see an image attached …", 38 prompt tokens on both) and no encoder step runs without
  an image.
- **End to end through llama-swap**: after the reload, `POST /v1/chat/completions` with
  `"model": "qwen4-b580-1"` and the same image returned HTTP 200 with the dashboard description
  quoted above and the expected numbers: 326 prompt tokens cold at 153.0 tok/s, 19.2 tok/s
  decode (`terminal/strata-qwen4-q6-intel-1.log:116`, copied as
  `artifacts/engine-intel-1-vision-run2.log:51`; response body
  `artifacts/llamaswap-b580-1-image.json`). The 112.6 s wall (model load + encode + 397 tokens)
  was measured by the calling client this session; that capture was not archived.
- **A first decode after a fresh load is slower** (18.2 and 19.2 tok/s here vs 32.7–36.1 later;
  the 3060 read 31.8 here and 64.8 only in the later restore run,
  `artifacts/restore-3060-image.json` = `terminal/strata-qwen4-35b-a3b-ud-q6_k_xl.log:16568`).
  That is interpreted as a cold expert cache, not proven: the hit rates went 71.4 → 78.7 →
  70.8 %, not monotonically. The 19.2 tok/s request is the proxy run above, whose only extra
  work is the image.

## Restore

llama-swap active, `qwen4-q6` (3060) loaded and answering on :8080 — text "RESTORED" at
77.1 tok/s (`artifacts/restore3-3060-text.json`) and an image request at 199.9 tok/s prompt /
64.8 tok/s decode (`artifacts/restore-3060-image.json`; both HTTP 200)—
:8111 free, no SYCL engine and no `strata-vision` of the B580 arm left (the resident encoder
process belongs to the 3060's upstream server, which runs with vision), `engine_backend`
untouched. The evidence index was regenerated with `python tools/bench_results_index.py`
(`python tools/check --only docs`: 7/7 passed).

## Limits (not verified here)

- **1 of 3 cards measured with vision.** Cards 0 and 2 have the identical `vision` block
  (byte-identical) and `--vision`, and the vision path is card-independent by inspection, but
  neither card was started with it: that is inspection, not measurement.
- **The picture is a layout fixture with illustrative values** (`docs/TERMINAL.md:268`), not a
  hardware screenshot. Its strings are ground truth for this check only as the two engines read
  them; nothing here validates the fixture's own numbers.
- **One unique image measured.** The 10.6 s CPU figure is one picture at the config's 300-token
  clamp; bigger pictures (up to `max_tokens`) cost more. Its raw `/proc` capture is not archived.
- **Ground truth is the engines' agreement**, not an independent inspection of the screenshot:
  two different engines (SYCL engine + CUDA engine) read nearly the same strings, with one
  shared digit misread (8095 → 8085) and two extra errors in the proxy answer.
- **"Cold expert cache" is an interpretation**, not a measured cause: the three image requests
  hit 71.4, 78.7 and 70.8 %, not a monotone rise; the matching 3060 figure (64.8 tok/s) is from
  a later restore run, not a paired first request.
- **No VRAM instrument**: the B580 exposes no VRAM counter via sysfs; the evidence is the
  engine's own "MiB of VRAM free" line and the slot count, as planned.
- The 3060's own encoder CPU time was not measured this session (its config is untouched).
