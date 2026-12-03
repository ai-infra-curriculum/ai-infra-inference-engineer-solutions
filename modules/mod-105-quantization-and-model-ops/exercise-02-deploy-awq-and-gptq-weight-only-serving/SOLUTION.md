# Solution — Exercise 02: Deploy AWQ and GPTQ Weight-Only Serving

> Paired learning file: [`lessons/mod-105-quantization-and-model-ops/exercises/exercise-02-deploy-awq-and-gptq-weight-only-serving.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-105-quantization-and-model-ops/exercises/exercise-02-deploy-awq-and-gptq-weight-only-serving.md)
> Module: `mod-105-quantization-and-model-ops`
> Type: implementation / serving walkthrough

## 1. Solution overview

The learner serves the **same base model** under two different 4-bit *weight-only*
post-training quantization recipes — **AWQ** and **GPTQ** — produces a side-by-side
comparison against the FP16 baseline, and picks the winner for a specified workload.

- **AWQ (Activation-aware Weight Quantization).** Lin, J. et al.,
  *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*,
  MLSys 2024 (arXiv:2306.00978). Key idea: a small number of weight channels
  dominate the activation outlier distribution; scale those channels
  before applying symmetric per-group round-to-nearest 4-bit quantization. No gradient
  descent during calibration; one forward pass to measure activation stats is enough.
- **GPTQ.** Frantar, E. et al., *GPTQ: Accurate Post-Training Quantization for
  Generative Pre-trained Transformers* (arXiv:2210.17323). Key idea: solve the
  per-layer quantization error using an approximate second-order (Hessian-based)
  method, column by column, with inverse-Hessian-reused updates. More calibration
  cost, generally slightly better accuracy at the same bit-width than vanilla RTN.

Weight-only means: **weights live at 4 bits in memory; activations stay at FP16/BF16**.
The forward pass dequantizes per-group just before the matmul, computes in FP16 tensor
cores, and stays in FP16 for the output. The win is memory bandwidth and HBM footprint,
not raw compute (as it would be for FP8/INT8 weights-and-activations). Because the
model is bandwidth-bound at small batch, weight-only typically wins at low and medium
concurrency and loses relative to BF16 at very large batch where compute dominates.

The exercise's deliverable:

1. Two running endpoints: one AWQ, one GPTQ, both from the same base checkpoint.
2. A latency/throughput comparison vs the FP16/BF16 baseline.
3. An accuracy regression check vs the baseline on a fixed eval.
4. A short recommendation: AWQ, GPTQ, or neither, for a specified workload and GPU.

## 2. Implementation

Directory layout to produce alongside this `SOLUTION.md`:

```
exercise-02-deploy-awq-and-gptq-weight-only-serving/
├── SOLUTION.md                 (this file)
├── quantize/
│   ├── make_awq.sh             # AutoAWQ / llm-awq quantization
│   ├── make_gptq.sh            # AutoGPTQ / GPTQModel quantization
│   └── calib.py                # shared calibration-data loader
├── serve/
│   ├── vllm_awq.sh             # vLLM with --quantization awq
│   ├── vllm_gptq.sh            # vLLM with --quantization gptq
│   └── baseline_fp16.sh        # FP16 baseline on the same GPU
├── eval/
│   ├── latency_bench.py        # TTFT, ITL, tokens/s at multiple concurrencies
│   └── accuracy_check.py       # ppl delta + exact-match vs baseline
└── results/
    └── report.md
```

### 2.1 Choose a base model and calibration set

Pick a model class well-covered by both recipes' upstream testing. A Llama-3-8B-class
or Qwen2-7B-class instruction model is the reference choice. Record:

- Base model name and digest (hash of the weight files).
- Calibration dataset: a 512–1024-sample mix matching the serving distribution. If the
  target workload is RAG, calibrate on retrieved-passage-plus-query samples, not raw
  wikitext. Calibration data is the single biggest lever for both recipes' resulting
  quality.

### 2.2 AWQ quantization

Using the `AutoAWQ` library (version-pin against the release the course targets):

```bash
# quantize/make_awq.sh
set -euo pipefail

: "${MODEL:=meta-llama/Meta-Llama-3-8B-Instruct}"
: "${OUT:=./awq-ckpt}"
: "${CALIB:=./calib.jsonl}"

python - <<PY
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("${MODEL}")
model = AutoAWQForCausalLM.from_pretrained("${MODEL}", safetensors=True)

quant_config = {
    "zero_point": True,     # asymmetric quantization
    "q_group_size": 128,    # group size — 128 is the common default
    "w_bit": 4,             # 4-bit weights
    "version": "GEMM",      # GEMM kernel; "GEMV" is an alternative for small-batch
}

# calib: list of strings. Use representative serving distribution.
import json
calib = [json.loads(l)["text"] for l in open("${CALIB}")]
model.quantize(tok, quant_config=quant_config, calib_data=calib)
model.save_quantized("${OUT}")
tok.save_pretrained("${OUT}")
PY
```

Points to capture in the write-up:

- `q_group_size=128` is the canonical default and matches vLLM's AWQ kernel
  expectations. Smaller groups (64) give slightly better accuracy at slightly worse
  throughput; 32 is rarely worthwhile.
- `zero_point=True` (asymmetric) is required for most AWQ pipelines and matches the
  AWQ paper's recipe. Symmetric (`zero_point=False`) exists but is not the default.
- `version="GEMM"` is the throughput-oriented kernel; `GEMV` is optimized for
  batch 1 / decode-only shapes. Document which you picked and why.
- Calibration is single-forward-pass — AWQ does not do gradient descent — so the
  entire calibration step typically runs in minutes on one GPU for 7B–8B models.

### 2.3 GPTQ quantization

Using `GPTQModel` (actively maintained successor to `AutoGPTQ`):

```bash
# quantize/make_gptq.sh
set -euo pipefail

: "${MODEL:=meta-llama/Meta-Llama-3-8B-Instruct}"
: "${OUT:=./gptq-ckpt}"
: "${CALIB:=./calib.jsonl}"

python - <<PY
from gptqmodel import GPTQModel, QuantizeConfig

cfg = QuantizeConfig(
    bits=4,
    group_size=128,
    desc_act=True,     # activation-order (act-order); recommended for accuracy
    sym=True,          # symmetric — common default for GPTQ kernels
)

import json
calib = [{"text": json.loads(l)["text"]} for l in open("${CALIB}")][:512]

model = GPTQModel.load("${MODEL}", cfg)
model.quantize(calib)
model.save("${OUT}")
PY
```

Points to capture:

- `desc_act=True` (activation-order) reorders the Hessian columns by activation
  magnitude before the per-column quantization sweep. It materially improves
  perplexity on most models; the small kernel-support caveat is that older vLLM /
  ExLlama kernels sometimes did not support act-order combined with certain group
  sizes — verify your target engine supports `desc_act=True` + `group_size=128`.
- `sym=True` matches the kernel path most inference engines pick by default; some
  engines also support asymmetric GPTQ (the extra zero-point requires more memory
  per group and may regress throughput).
- GPTQ calibration is more expensive than AWQ because it does per-column Hessian
  updates layer by layer. For 7B–8B models expect tens of minutes on one GPU; record
  the wall-clock cost in the report.

### 2.4 Serve both on vLLM

Both recipes land as checkpoints that vLLM reads directly; the flag selects the
kernel path.

```bash
# serve/vllm_awq.sh
exec python -m vllm.entrypoints.openai.api_server \
  --model "${AWQ_CKPT:-./awq-ckpt}" \
  --quantization awq \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8001
```

```bash
# serve/vllm_gptq.sh
exec python -m vllm.entrypoints.openai.api_server \
  --model "${GPTQ_CKPT:-./gptq-ckpt}" \
  --quantization gptq \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8002
```

vLLM also supports **Marlin** kernels — fused INT4 GEMM kernels that are substantially
faster than the stock AWQ/GPTQ GEMM path on supported GPUs. Flags:

- `--quantization awq_marlin` — run an AWQ checkpoint on Marlin kernels.
- `--quantization gptq_marlin` — run a GPTQ checkpoint on Marlin kernels.

For a submission that reports "the fastest configuration", run both the stock kernel
and the Marlin kernel on the same checkpoint and report both numbers. Marlin only
runs on compatible GPUs (Ampere and newer with tensor cores); older generations fall
back to the stock kernel.

### 2.5 Benchmark

Use the same latency harness as Exercise 01 (TTFT, ITL, tokens/s, matched concurrency
and tokenization). The report template columns:

| Config | Mem (GiB) | TTFT p50 | TTFT p95 | ITL p95 | Tok/s @ cc=1 | Tok/s @ cc=32 |
|---|---|---|---|---|---|---|
| FP16 baseline | | | | | | |
| AWQ (GEMM) | | | | | | |
| AWQ (Marlin) | | | | | | |
| GPTQ (stock) | | | | | | |
| GPTQ (Marlin) | | | | | | |

Memory column is key — the whole point of weight-only quant is to free HBM. Record
`nvidia-smi --query-gpu=memory.used --format=csv` after steady state.

### 2.6 Accuracy regression

The pattern is identical to Exercise 01:

1. Greedy exact-match (temperature 0) vs FP16 baseline on a 50-prompt set. 4-bit
   weight-only typically yields **lower** exact-match overlap than FP8 on the same
   base model (often 70–90 %), because 4-bit error is larger. The relevant
   quality gate is usually a downstream task eval, not raw exact-match.
2. Perplexity on a held-out corpus. Published AWQ and GPTQ papers report around
   0.1–0.4 ppl increase over FP16 on wikitext-2 for 7B models at 4-bit `g=128`.
   The exact number is a function of model, calibration data, and kernel path.
   Treat > 0.5 absolute ppl increase as a flag to debug calibration.

A rigorous submission runs one downstream eval (e.g. 500 MMLU items) and reports
absolute-score delta to the FP16 baseline. See
[Exercise 04](../exercise-04-accuracy-regression-gate-authoring/SOLUTION.md) for how
to formalize the gate.

### 2.7 Recommendation write-up

Model framing:

- **Pick AWQ when** the workload is dominated by decode (ITL, not prefill), latency
  matters more than absolute accuracy on hardest items, and the Marlin kernel path
  is available on the serving GPU.
- **Pick GPTQ when** accuracy on hardest items matters (longer-context reasoning,
  structured output) and the small accuracy edge from the Hessian-based recipe is
  worth the longer calibration time.
- **Pick neither when** FP8 hardware (Hopper / Ada) is available and vendor FP8
  kernels have reached parity. FP8 preserves both weight *and* activation precision
  and typically closes most accuracy delta while winning on throughput at high
  concurrency. This exercise still has pedagogical value: AWQ and GPTQ are the
  dominant 4-bit paths on pre-Hopper hardware.

## 3. Validation steps

1. **Both endpoints serve.** `curl -s $URL/v1/models` returns the expected model
   name on both ports. `curl -s $URL/v1/completions -d '{...}'` returns a valid
   completion with `finish_reason` set.
2. **Memory footprint check.** AWQ and GPTQ should both use ≈ 25–30 % of the FP16
   memory for weights. Confirm with `nvidia-smi` after model load, before any
   requests. A result anywhere near 50 % or 100 % indicates the quantized weights
   were silently loaded as FP16 (common when `--quantization` flag typo falls back).
3. **Kernel engagement.** For vLLM, confirm `quantization=awq` (or `gptq`, or the
   `_marlin` variant) in startup logs. For Marlin specifically, the startup log
   explicitly reports the Marlin kernel initialization.
4. **Accuracy gate.** Perplexity delta vs FP16 baseline ≤ 0.5 absolute on a fixed
   held-out slice; downstream task delta ≤ 2 % absolute on at least one benchmark.
5. **Determinism inside each engine.** Same engine, `temperature=0`, same seed →
   same output tokens across runs. If violated, latency numbers are suspect.
6. **Kernel-path independence check.** Marlin vs stock on the same checkpoint
   should produce *identical* greedy outputs (kernels differ in speed, not math,
   when they implement the same quantization). A difference indicates kernel bug
   or mis-coded dequantization — stop and investigate.

## 4. Rubric / review checklist

Score 0 / 1 / 2. Passing: ≥ 18 / 24.

| # | Item | Points |
|---|---|---|
| 1 | Base model chosen and digest recorded | 2 |
| 2 | AWQ quantization scripted, kernel-aware flags documented | 2 |
| 3 | GPTQ quantization scripted, `desc_act` and `sym` settings justified | 2 |
| 4 | Calibration data representative of serving distribution | 2 |
| 5 | Both endpoints run and pass model-identity + completion smoke test | 2 |
| 6 | Latency table includes stock-kernel and Marlin-kernel rows | 2 |
| 7 | Memory footprint recorded and matches 4-bit expectations | 2 |
| 8 | Accuracy regression (ppl + at least one downstream eval) | 2 |
| 9 | Recommendation ties observed numbers to specific workload, not generic claims | 2 |
| 10 | Marlin vs stock kernel-path equivalence verified | 2 |
| 11 | Engine version, quant library version, and GPU recorded in results | 2 |
| 12 | Trade-offs with FP8 called out explicitly (weight-only vs weight+act) | 2 |

## 5. Common mistakes

- **Calibration data chosen for convenience, not relevance.** The single most common
  cause of unexpected accuracy loss. If the serving workload is customer-support
  chat, calibrate on customer-support chat.
- **Shipping GPTQ with `desc_act=False` by accident.** The default on some library
  versions is `False`; this materially degrades perplexity relative to the paper.
  Confirm and document the setting used.
- **Benchmarking only batch 1 and concluding "weight-only wins".** Weight-only's
  advantage shrinks as batch grows. A benchmark at single-stream makes 4-bit look
  excellent; the same config at batch 32 can underperform BF16 if compute saturates.
- **Mixing up `q_group_size`.** AWQ and GPTQ both default to 128. If quantization
  and serving disagree on group size, kernels may silently fall back or reject.
- **Treating 4-bit exact-match overlap like FP16.** 4-bit weight-only is a larger
  numerical perturbation than FP8 and will differ from FP16 on more tokens. The
  real gate is task accuracy, not greedy string match.
- **Running Marlin on an unsupported GPU and reporting the stock-kernel numbers as
  Marlin.** The flag accepts the kernel name but vLLM logs the actual engaged path
  on startup. Read the logs.
- **Confusing "4-bit" with "INT4 quantize-dequantize in the matmul".** Weight-only
  dequantizes to FP16 before matmul; activations never enter INT4. This matters for
  numerical-intuition conversations with ML engineers and for comparisons to FP8
  (which does quantize activations).

## 6. References

- Lin, J. et al. *AWQ: Activation-aware Weight Quantization for LLM Compression
  and Acceleration.* MLSys 2024 (arXiv:2306.00978).
- Frantar, E. et al. *GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers.* ICLR 2023 (arXiv:2210.17323).
- vLLM documentation — quantization section, AWQ/GPTQ/Marlin kernel flags
  (practitioner implementation; pin to the release used).
- AutoAWQ / `llm-awq` upstream project READMEs — calibration data and
  quantization configuration knobs (practitioner implementation).
- GPTQModel / AutoGPTQ upstream project READMEs — `desc_act`, `group_size`, and
  symmetric vs asymmetric options (practitioner implementation).
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — model-supply-chain categories apply when accepting third-party AWQ/GPTQ
  checkpoints; verify origin and checksum.
- [mitre-atlas](https://atlas.mitre.org/) — relevant for adversarial-model-supply
  threats on externally sourced quantized checkpoints.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) — MAP and
  MEASURE functions motivate recording calibration data, library versions, and
  accuracy deltas as governance artifacts.
