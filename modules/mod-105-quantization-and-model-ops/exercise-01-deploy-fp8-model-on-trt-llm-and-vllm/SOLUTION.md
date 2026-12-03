# Solution — Exercise 01: Deploy an FP8 Model on TRT-LLM and vLLM

> Paired learning file: [`lessons/mod-105-quantization-and-model-ops/exercises/exercise-01-deploy-fp8-model-on-trt-llm-and-vllm.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-105-quantization-and-model-ops/exercises/exercise-01-deploy-fp8-model-on-trt-llm-and-vllm.md)
> Module: `mod-105-quantization-and-model-ops`
> Type: implementation / serving walkthrough

## 1. Solution overview

The learner takes a public instruction-tuned base checkpoint (reference model: a
Llama-3-8B-class model), produces or acquires an **FP8** variant, and brings it up on
two engines side-by-side: **TensorRT-LLM** (NVIDIA's compiled-engine stack) and
**vLLM** (PagedAttention-based Python-first stack). The deliverable is:

1. Two running endpoints that serve the same FP8 checkpoint through an OpenAI-compatible
   API.
2. A latency/throughput comparison at matched concurrency.
3. An accuracy sanity check against the FP16/BF16 baseline on a small, fixed prompt
   set (perplexity on a held-out corpus or exact-match on a golden-set).
4. A short decision write-up: which engine wins for which request shape, and why.

FP8 in this exercise refers to the two IEEE-style 8-bit floating-point formats defined
by NVIDIA/Arm/Intel (2022): **E4M3** (dynamic range ≈ ±448, mantissa-heavy, used for
weights and activations in forward pass) and **E5M2** (dynamic range ≈ ±57 344,
exponent-heavy, used for gradients in training; for inference it is used mainly for
KV cache). On Hopper (H100) and newer, FP8 is a first-class tensor-core datatype;
on Ada (L40S) it is supported for inference only. On Ampere (A100) and older,
FP8 falls back to emulation and should not be benchmarked as a production target.

Why this exercise exists: every inference engineer must be able to stand up the same
quantized checkpoint on at least two engines and compare. The two serve very different
operational niches — TRT-LLM compiles an engine per model/shape with offline tuning and
is the lowest-latency path on NVIDIA GPUs; vLLM is dynamic, hot-swaps models, and ships
new features first. Choosing between them for a given workload is a recurring
inference-engineering decision.

## 2. Implementation — worked walkthrough

Directory layout to produce alongside this `SOLUTION.md`:

```
exercise-01-deploy-fp8-model-on-trt-llm-and-vllm/
├── SOLUTION.md                 (this file)
├── fp8/
│   ├── quantize_modelopt.sh    # FP8 PTQ via NVIDIA ModelOpt
│   └── fetch_prequantized.sh   # alternative: pull a pre-FP8 checkpoint
├── trtllm/
│   ├── build_engine.sh         # compile the TRT-LLM engine
│   ├── launch_server.sh        # serve via Triton or trtllm-serve
│   └── engine_config.yaml
├── vllm/
│   ├── launch_server.sh        # vLLM OpenAI server with --quantization=fp8
│   └── vllm_config.env
├── eval/
│   ├── latency_bench.py        # TTFT / ITL / throughput
│   ├── accuracy_check.py       # perplexity + exact-match on fixed prompts
│   └── prompts/
│       ├── short.jsonl
│       └── long.jsonl
└── results/
    └── report_template.md
```

### 2.1 Pick an FP8 source

Two paths; a strong submission documents the choice.

**Path A — Use a pre-FP8 checkpoint.** NVIDIA, Meta, and several community publishers
ship FP8 variants (naming convention typically contains `FP8` or `fp8` and sometimes
the scaling scheme, e.g. `FP8-dynamic`). This is the fastest path and the one most
production teams follow when the publisher's quantization matches the serving stack's
expectations.

**Path B — Produce FP8 locally with NVIDIA TensorRT Model Optimizer (ModelOpt).**
ModelOpt is the officially supported PTQ (post-training quantization) and QAT library
for TRT-LLM. The minimal PTQ call:

```bash
# fp8/quantize_modelopt.sh
set -euo pipefail

: "${MODEL:=meta-llama/Meta-Llama-3-8B-Instruct}"
: "${OUT:=./fp8-ckpt}"

python -m modelopt.torch.quantization.scripts.ptq \
  --pyt_ckpt_path "$MODEL" \
  --qformat fp8 \
  --calib_size 512 \
  --calib_dataset cnn_dailymail \
  --export_path "$OUT"
```

Points to call out in the write-up:

- `--qformat fp8` selects ModelOpt's FP8 recipe (weights in E4M3, activations in E4M3,
  per-tensor dynamic scales by default; KV cache FP8 is enabled separately with
  `--kv_cache_qformat fp8`).
- `--calib_size` of 512 is the published starting point for 7B–13B models; smaller
  sizes save calibration time but increase outlier risk. A strong submission measures
  perplexity at 128, 512, and 2 048 samples and reports the knee.
- Calibration data **must** be representative of the serving distribution for the
  outlier statistics to be useful; `cnn_dailymail` is a standard public baseline but
  domain-specific data is strictly better.

### 2.2 TRT-LLM engine build and serve

The TRT-LLM flow is **compile then serve**:

```bash
# trtllm/build_engine.sh
set -euo pipefail

: "${CKPT:=../fp8/fp8-ckpt}"
: "${ENGINE_DIR:=./engine}"
: "${TP:=1}"

trtllm-build \
  --checkpoint_dir "$CKPT" \
  --output_dir "$ENGINE_DIR" \
  --gemm_plugin fp8 \
  --use_fp8_context_fmha enable \
  --use_paged_context_fmha enable \
  --max_num_tokens 8192 \
  --max_batch_size 128 \
  --tp_size "$TP"
```

Notes the learner should capture:

- `--gemm_plugin fp8` enables the FP8 GEMM plugin on compatible GPUs.
- `--use_fp8_context_fmha` turns on FP8-compatible fused multi-head attention; without
  it, the attention block falls back to FP16 and the gains shrink.
- `--max_num_tokens` and `--max_batch_size` are compile-time ceilings. Pick them to
  cover the expected production shape with some headroom — but not 10× headroom, as
  wasted shape coverage inflates engine size and kernel-tuning time.
- `--tp_size` is tensor-parallel degree, baked into the engine. Changing TP requires
  a rebuild.

Launch the OpenAI-compatible server (`trtllm-serve` as of TRT-LLM 0.13; earlier
versions go through Triton with the TensorRT-LLM backend):

```bash
# trtllm/launch_server.sh
set -euo pipefail

exec trtllm-serve \
  "$ENGINE_DIR" \
  --tokenizer "$CKPT" \
  --host 0.0.0.0 --port 8001 \
  --max_batch_size 128
```

### 2.3 vLLM serve

vLLM consumes FP8 checkpoints directly; it does not require a compile step. The
server flag that matters is `--quantization fp8`:

```bash
# vllm/launch_server.sh
set -euo pipefail

: "${CKPT:=../fp8/fp8-ckpt}"

exec python -m vllm.entrypoints.openai.api_server \
  --model "$CKPT" \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8002
```

Points to capture:

- `--quantization fp8` tells vLLM to interpret the checkpoint as FP8 and use its
  FP8 kernels (CUTLASS / Marlin on Hopper, and the appropriate kernels on L40S).
- `--kv-cache-dtype fp8` is independent of weight quantization; a conservative first
  pass uses FP16 KV with FP8 weights, which keeps accuracy closer to baseline while
  still freeing memory.
- vLLM's FP8 path matrix (which kernels engage on which GPU / which checkpoint
  encoding) changes quickly; the learner should record the vLLM commit/version in
  the results and not assume parity across releases.

### 2.4 Benchmark side by side

Benchmark at **matched concurrency and matched tokenization**. Hitting both servers
with the same `/v1/completions` requests avoids an entire class of apples-to-oranges
mistakes.

```python
# eval/latency_bench.py (sketch)
import argparse, asyncio, httpx, json, time

async def run(url, prompt, max_tokens, model):
    t0 = time.perf_counter()
    first = None
    tokens = 0
    async with httpx.AsyncClient(timeout=None) as c:
        async with c.stream("POST", url, json={
            "model": model, "prompt": prompt, "max_tokens": max_tokens,
            "stream": True, "temperature": 0.0,
            # Ask the server for authoritative token counts in the final chunk.
            # Both engines may batch multiple decoded tokens into a single SSE
            # event, so counting events would understate tokens/s.
            "stream_options": {"include_usage": True},
        }) as r:
            async for line in r.aiter_lines():
                if not line.startswith("data: "): continue
                payload = line[6:]
                if payload.strip() == "[DONE]": break
                chunk = json.loads(payload)
                if chunk.get("choices") and chunk["choices"][0].get("text"):
                    if first is None:
                        first = time.perf_counter()
                if chunk.get("usage"):
                    tokens = chunk["usage"].get("completion_tokens", tokens)
    end = time.perf_counter()
    return {"ttft": first - t0, "itl": (end - first) / max(tokens - 1, 1),
            "total": end - t0, "tokens": tokens}

# repeat across --concurrency N --prompts short.jsonl and long.jsonl,
# summarize p50 / p95 TTFT, p95 ITL, tokens/s/replica.
```

Minimum reporting table:

| Engine | Prompt set | Concurrency | TTFT p50 | TTFT p95 | ITL p95 | Tokens/s |
|---|---|---|---|---|---|---|
| TRT-LLM FP8 | short | 1 | | | | |
| TRT-LLM FP8 | short | 32 | | | | |
| TRT-LLM FP8 | long | 32 | | | | |
| vLLM FP8 | short | 1 | | | | |
| vLLM FP8 | short | 32 | | | | |
| vLLM FP8 | long | 32 | | | | |
| FP16 baseline (either engine) | short | 32 | | | | |

### 2.5 Accuracy sanity check

Two cheap checks that catch almost all quantization mistakes:

1. **Fixed-prompt exact match (determinism).** Set `temperature=0`, sample 50 prompts
   that each generate ≤ 128 tokens, and diff greedy outputs between FP16 baseline and
   FP8. A healthy FP8 PTQ yields high but not 100 % overlap (common ranges: 80–95 %
   exact-match for 7B–8B models on short answers). Zero or near-zero overlap
   indicates a scale-propagation or dtype-tag mistake.
2. **Perplexity on a held-out slice.** Run `lm-eval`-style perplexity on a short
   fixed corpus (e.g. `wikitext-2` 2 048 tokens). Report the FP8 ppl and the FP16
   baseline ppl; the delta is the "quantization tax". A delta of ≤ 2 % relative is
   the common pass bar for FP8 on instruction-tuned ≥ 7B models.

A rigorous submission also runs a small task benchmark (e.g. MMLU subset or an
internal eval set). Treat scores that drift > 2 % absolute as a failed gate (details
in [Exercise 04](../exercise-04-accuracy-regression-gate-authoring/SOLUTION.md)).

### 2.6 Decision write-up

Two or three paragraphs reflecting what was observed. A model structure:

- **Workload fit.** Where did each engine win? TRT-LLM typically wins on steady-state
  single-model latency once the engine is compiled; vLLM typically wins on first-
  request latency and on workloads that benefit from aggressive prefix caching.
- **Operability.** TRT-LLM requires a rebuild on TP/shape changes; vLLM does not.
  TRT-LLM uses a Triton or `trtllm-serve` deployment pattern; vLLM is a single
  Python process. Lifecycle, rollout, and image size differ.
- **Supported matrix.** FP8 kernel coverage and accuracy depend on GPU family, engine
  version, and checkpoint encoding. Freeze the matrix the team actually ships on and
  revisit quarterly; the matrix in this document is a snapshot and will drift.

## 3. Validation steps

A graded submission is validated with these concrete checks. Each is scriptable; the
`eval/` directory above should contain the runner.

1. **Both endpoints serve the same model identity.** `curl -s $URL/v1/models` returns
   a model name that the learner can tie back to the FP8 checkpoint digest.
2. **FP8 kernels actually engaged.** For vLLM, confirm `quantization=fp8` in the
   startup logs and `kv_cache_dtype=fp8` if used. For TRT-LLM, confirm
   `fp8=True` in the engine config and FP8 GEMM plugin init lines in the build log.
3. **Latency improves vs FP16.** TTFT p95 and tokens/s for FP8 should both be
   strictly better than the FP16 baseline on the same GPU class and concurrency.
   If not, the FP8 path is misconfigured (weights loaded as FP16, FP8 kernels
   falling back to emulation, or CUDA graphs disabled).
4. **Accuracy does not regress beyond threshold.** `accuracy_check.py` reports
   relative perplexity delta ≤ 2 % and exact-match ≥ 80 % against FP16 baseline for
   a 7B–8B instruction model on a short greedy prompt set. If the model class is
   different, pick thresholds from the published quant paper for that class — never
   relax thresholds without reading the paper.
5. **Determinism inside each engine.** Same engine, `temperature=0`, same seed →
   same output tokens across repeated runs. If an engine fails this, the latency
   numbers are suspect because non-determinism can mask or magnify tail behaviors.
6. **GPU utilization is sensible.** `nvidia-smi dmon` or DCGM samples show
   compute utilization climbing under load (≥ 50 % sustained at batch 32 on a
   single H100 is typical for 7B–8B FP8 serving; much lower implies CPU or
   tokenizer bottleneck).

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), or 2 (fully correct). Passing: ≥ 16 / 22.

| # | Item | Points |
|---|---|---|
| 1 | FP8 source documented (path A or B) with version/commit pinning | 2 |
| 2 | TRT-LLM engine build command correct for FP8 (gemm + FMHA plugins) | 2 |
| 3 | vLLM launch flags correct for FP8 weights and KV dtype | 2 |
| 4 | Both endpoints start and serve `/v1/models` identity check | 2 |
| 5 | Latency table includes TTFT p50/p95, ITL p95, tokens/s at multiple concurrencies | 2 |
| 6 | Accuracy sanity check vs FP16 baseline (ppl delta + exact-match) | 2 |
| 7 | GPU-class / engine-version matrix recorded in results | 2 |
| 8 | Decision write-up ties observed numbers to workload fit, not generic claims | 2 |
| 9 | Config files and launch scripts are version-controlled and reproducible | 2 |
| 10 | Benchmarks run at matched concurrency/tokenization across engines | 2 |
| 11 | Known FP8 gotchas called out (E4M3 vs E5M2, Ampere unsupported, KV-dtype independence) | 2 |

## 5. Common mistakes

- **Running the FP8 build on Ampere (A100) and reporting the numbers.** FP8 on
  pre-Hopper hardware falls back to emulation or FP16 kernels; the measurement is
  meaningless. State the GPU family explicitly and pick Hopper / Ada for real numbers.
- **Mixing up E4M3 and E5M2.** For inference, weights and activations are E4M3; KV
  cache is also typically E4M3 unless the engine's docs say otherwise. E5M2 is a
  training-gradient format and should not appear in a forward-only deployment except
  where the engine documents it.
- **Calibrating on the wrong distribution.** Using `wikitext` to calibrate a
  customer-support chat model produces outlier scales that do not match production
  activations. Always calibrate on data representative of the serving traffic.
- **Comparing TRT-LLM and vLLM at a batch size one engine was not tuned for.**
  TRT-LLM engines are compile-time pinned on `max_batch_size` and `max_num_tokens`;
  pushing past those falls back or rejects, and pulling below them wastes capacity.
- **Enabling FP8 KV cache without checking accuracy.** FP8 weights with FP16 KV is a
  safer first step; FP8 KV is additive and should be validated with its own ppl
  check. Treat KV quantization as a second commit.
- **Forgetting to pin engine and ModelOpt versions.** FP8 kernel coverage and config
  flag names change between releases. Record the exact commits for both engines, or
  the results page quickly becomes impossible to reproduce.
- **Reading an FP16 fallback as a successful FP8 run.** Many engines happily fall
  back when a kernel is missing. Always confirm FP8 kernels engaged (startup log
  grep, Nsight trace, or kernel-name tracing with `CUDA_LAUNCH_BLOCKING=1`).

## 6. References

- NVIDIA TensorRT-LLM documentation and release notes — FP8 quantization, engine
  build flags, `trtllm-build` CLI reference (practitioner implementation;
  version-pin to the release used).
- vLLM documentation — quantization section, FP8 serving examples, KV-cache dtype
  flag (practitioner implementation; version-pin to the release used).
- NVIDIA TensorRT Model Optimizer (ModelOpt) documentation — FP8 PTQ recipe,
  calibration data guidance (practitioner implementation).
- Micikevicius, P. et al. *FP8 Formats for Deep Learning.* arXiv:2209.05433 — the
  joint NVIDIA/Arm/Intel paper that defines E4M3 and E5M2.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/) —
  model-supply-chain and integrity categories apply when consuming third-party
  FP8 checkpoints; verify checksums and provenance.
- [mitre-atlas](https://atlas.mitre.org/) — surveys adversarial model-supply and
  inference-time threats relevant when accepting a pre-quantized checkpoint.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) — MAP and
  MEASURE functions motivate recording the engine/GPU/version matrix and accuracy
  deltas as governance artifacts.
