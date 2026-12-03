# Solution — Exercise 03: safetensors → GGUF → TRT-LLM Engine Round-Trip and Validate

> Paired learning file: [`lessons/mod-105-quantization-and-model-ops/exercises/exercise-03-safetensors-gguf-trt-engine-roundtrip-and-validate.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-105-quantization-and-model-ops/exercises/exercise-03-safetensors-gguf-trt-engine-roundtrip-and-validate.md)
> Module: `mod-105-quantization-and-model-ops`
> Type: implementation / model-format plumbing

## 1. Solution overview

The learner performs an end-to-end model-format round trip on one base checkpoint and
proves equivalence by running the **same prompts** through each format and comparing
outputs. The round trip:

```
safetensors (HF hub)  ──(llama.cpp convert)──▶  GGUF  ──(quantize)──▶  GGUF-Q4_K_M
                      ──(trtllm-build)────────▶  TRT-LLM engine
```

Three formats, three distinct runtimes, one source of truth. The check has a clear
production value: teams routinely migrate models between frameworks (research →
production, training → serving, cloud GPU → laptop CPU), and silently losing
precision, token ordering, or tokenizer behavior during a format conversion is one
of the easiest ways to ship a broken model.

The deliverable:

1. A working safetensors → GGUF conversion with the base precision preserved.
2. A quantized GGUF (Q4_K_M) suitable for CPU / Metal / small-GPU serving.
3. A TRT-LLM engine built from the same safetensors base.
4. A validation table showing that all three runtimes produce the same outputs
   on a fixed greedy prompt set, within documented quantization-induced drift.
5. A short write-up describing *where* equivalence breaks down (e.g. after Q4
   quantization) and *why* that drift is expected.

**Format notes.**

- **safetensors.** The HuggingFace-maintained tensor serialization format
  ([huggingface/safetensors](https://github.com/huggingface/safetensors)). Memory-
  mapped, no `pickle` deserialization (so no arbitrary-code-execution risk),
  one or many `.safetensors` files per checkpoint plus a sidecar `*.index.json`
  when sharded. The de-facto distribution format for open-weights models.
- **GGUF.** The format used by **llama.cpp**
  ([ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)). Single file, embeds
  tokenizer, metadata, and all weight tensors. Used by llama.cpp, ollama, LM Studio,
  and other local inference tools. Supports many quantization encodings
  (Q2_K … Q8_0, `_K`-family with k-quants, `_0` / `_1` legacy, etc.).
- **TRT-LLM engine.** A compiled artifact produced by NVIDIA TensorRT-LLM
  (`trtllm-build`) — a `.engine` binary plus a JSON config describing shapes,
  precision, and plugin layout. Not portable across GPU architectures or TRT
  versions.

## 2. Implementation

Directory layout to produce alongside this `SOLUTION.md`:

```
exercise-03-safetensors-gguf-trt-engine-roundtrip-and-validate/
├── SOLUTION.md                 (this file)
├── scripts/
│   ├── fetch_safetensors.sh    # download base model
│   ├── convert_gguf.sh         # safetensors → GGUF (f16)
│   ├── quantize_gguf.sh        # GGUF f16 → Q4_K_M
│   └── build_trtllm_engine.sh  # safetensors → TRT-LLM engine
├── eval/
│   ├── prompts.jsonl           # fixed greedy prompts
│   ├── run_hf.py               # transformers reference runner
│   ├── run_llamacpp.py         # llama.cpp Python bindings
│   ├── run_trtllm.py           # TRT-LLM runner (or trtllm-serve + curl)
│   └── compare.py              # token-level diff + exact-match + ppl
└── results/
    ├── outputs_safetensors.jsonl
    ├── outputs_gguf_f16.jsonl
    ├── outputs_gguf_q4km.jsonl
    ├── outputs_trtllm.jsonl
    └── report.md
```

### 2.1 Fetch base safetensors

```bash
# scripts/fetch_safetensors.sh
set -euo pipefail
: "${MODEL:=meta-llama/Meta-Llama-3-8B-Instruct}"
: "${DST:=./models/base-safetensors}"

huggingface-cli download "$MODEL" --local-dir "$DST" --local-dir-use-symlinks False

# Record digest so downstream formats can be tied back:
sha256sum "$DST"/*.safetensors > "$DST/digest.txt"
```

The digest file anchors this exercise: later comparisons reference the same base.

### 2.2 safetensors → GGUF (preserve precision)

llama.cpp ships a converter script (`convert_hf_to_gguf.py` in current releases; old
releases used `convert.py`). Convert to `f16` first — keep the quantization step
separate so each transition has its own equivalence check.

```bash
# scripts/convert_gguf.sh
set -euo pipefail
: "${SRC:=./models/base-safetensors}"
: "${OUT:=./models/base-f16.gguf}"

python llama.cpp/convert_hf_to_gguf.py \
  "$SRC" \
  --outfile "$OUT" \
  --outtype f16
```

Points to capture:

- Choose `f16` (not `f32` or `q*`) for the first conversion. f32 is unnecessarily
  large; `q*` conflates two distinct transitions.
- The script bundles tokenizer and chat template into the GGUF. Many model-serving
  issues after a round trip trace back to tokenizer or chat-template drift; verify
  via the metadata-dump step below.

Inspect the resulting file:

```bash
python llama.cpp/scripts/gguf_dump.py ./models/base-f16.gguf | head -40
```

Confirm keys such as `general.architecture`, `tokenizer.ggml.model`, and
`general.quantization_version` match the source.

### 2.3 GGUF f16 → Q4_K_M

```bash
# scripts/quantize_gguf.sh
set -euo pipefail
: "${SRC:=./models/base-f16.gguf}"
: "${OUT:=./models/base-q4km.gguf}"

llama.cpp/build/bin/llama-quantize "$SRC" "$OUT" Q4_K_M
```

`Q4_K_M` is the mid-sized k-quant 4-bit format from llama.cpp:
- `K` family uses k-means-like super-block quantization with per-block scales and
  mins, giving materially better quality than legacy `Q4_0`/`Q4_1` at similar size.
- `M` is the medium variant; `S` (small) saves more memory, `L` (large) preserves
  more accuracy. `Q4_K_M` is the commonly used "ship-it" default for 4-bit GGUF.

Document file sizes before and after quantization. A ballpark for an 8B model:
~16 GB at f16 → ~5 GB at Q4_K_M.

### 2.4 safetensors → TRT-LLM engine

Build directly from the HF safetensors checkpoint. The exact `trtllm-build` CLI and
checkpoint-converter names change release to release; the shape below is
representative and should be matched against the TRT-LLM release pinned for the
course.

```bash
# scripts/build_trtllm_engine.sh
set -euo pipefail

: "${SRC:=./models/base-safetensors}"
: "${CKPT:=./models/trtllm-ckpt}"
: "${ENGINE:=./models/trtllm-engine}"
: "${TP:=1}"
: "${PRECISION:=bfloat16}"

# Step 1: convert HF checkpoint into TRT-LLM's intermediate checkpoint format
python TensorRT-LLM/examples/llama/convert_checkpoint.py \
  --model_dir "$SRC" \
  --output_dir "$CKPT" \
  --dtype "$PRECISION" \
  --tp_size "$TP"

# Step 2: compile the engine
trtllm-build \
  --checkpoint_dir "$CKPT" \
  --output_dir "$ENGINE" \
  --gemm_plugin "$PRECISION" \
  --max_batch_size 64 \
  --max_num_tokens 4096 \
  --max_input_len 2048
```

For a clean round-trip test, build at **the same dtype as the GGUF f16 step**
(`float16` or `bfloat16` — pick whatever the base model was trained in) so the
numerical baseline matches. Quantized TRT-LLM engines are covered in Exercise 01.

### 2.5 Shared prompt set and runners

Fix a prompt set upfront. A reasonable size is 20–50 short prompts with
`max_tokens=64`, plus 5–10 longer prompts with `max_tokens=256`.

```jsonl
{"id": "p01", "prompt": "The capital of France is", "max_tokens": 8}
{"id": "p02", "prompt": "Write a one-sentence summary of photosynthesis.", "max_tokens": 48}
...
```

Each runner reads `prompts.jsonl`, runs with `temperature=0`, `top_p=1`, no sampling,
and writes `{"id", "prompt", "output_text", "output_tokens"}` into its JSONL output.

**HF reference runner** (`run_hf.py`): `transformers.AutoModelForCausalLM.from_pretrained(..., torch_dtype=torch.float16)`,
then `.generate(do_sample=False)`. This is the baseline of record.

**llama.cpp runner** (`run_llamacpp.py`): use the Python binding (`llama_cpp.Llama`)
or shell out to `llama-cli -ngl N -p ... -n max_tokens --temp 0 --seed 0`. Run twice:
once against `base-f16.gguf` and once against `base-q4km.gguf`.

**TRT-LLM runner** (`run_trtllm.py`): use the `tensorrt_llm.runtime.ModelRunner` API
or `trtllm-serve` + HTTP. Greedy decode, temperature 0.

### 2.6 Compare

`eval/compare.py` produces a table. Minimum columns per prompt:

| id | hf tokens | gguf-f16 tokens | gguf-q4km tokens | trtllm tokens | hf vs f16 | hf vs q4km | hf vs trtllm |
|---|---|---|---|---|---|---|---|

The last three columns are the **first-divergence index** (-1 if identical). An
example interpretation table (realistic numbers for a Llama-3-8B-class model at
greedy decode on 20-token outputs):

| Comparison | Expected first-divergence | Expected exact-match rate | Expected ppl Δ |
|---|---|---|---|
| HF vs GGUF-f16 | large (often -1) | ≥ 95 % | ≤ 0.05 |
| HF vs GGUF-Q4_K_M | small (early) | 60–85 % | 0.1–0.4 |
| HF vs TRT-LLM (same dtype) | large (often -1) | ≥ 95 % | ≤ 0.05 |

Numbers are illustrative. The **expected pattern** — tight equivalence between HF
and GGUF-f16 and between HF and TRT-LLM at the same dtype, looser equivalence to
Q4_K_M — is the signal the learner must recover.

### 2.7 Explaining drift

A strong write-up explains each non-zero divergence:

- **HF vs GGUF-f16.** Should be near zero. Non-zero divergence indicates a
  tokenizer difference (common: HF uses a slow tokenizer by default on some models,
  GGUF embeds a fast tokenizer; byte-pair encoding normalization can drift at
  whitespace boundaries) or an attention-math kernel difference (flash-attention vs
  dot-product, rope precision). Investigate *both* possibilities.
- **HF vs GGUF-Q4_K_M.** Non-zero divergence is expected because Q4 is lossy.
  Validate magnitude via ppl delta; if a specific prompt diverges early and
  dramatically it may indicate a bad calibration-free quant for an outlier
  distribution — Q4_K_M quantizes without calibration data so pathological cases
  are not unheard of.
- **HF vs TRT-LLM.** Should be near zero at matched dtype. Non-zero divergence
  usually traces to RoPE frequency precision, attention kernel choice, or a
  tokenizer config that shipped a different `chat_template` in the engine's config
  JSON. Nsight traces and kernel-name logs disambiguate.

## 3. Validation steps

1. **All four outputs exist and are the same length.** `jq length` on each JSONL
   should equal the input prompt count. A format that failed to decode certain
   prompts (e.g. long-context llama.cpp rejection) must be re-run with the right
   context size.
2. **Tokenizer identity.** Confirm `tokenizer.ggml.tokens` (from GGUF metadata) is a
   permutation / superset of the HF tokenizer vocab. Any mismatch = the outputs are
   not comparable, stop and fix.
3. **f16 ↔ f16 agreement is tight.** HF vs GGUF-f16 and HF vs TRT-LLM should exhibit
   exact-match ≥ 95 % on short greedy prompts. Below that bar, investigate kernels
   and tokenizer before accepting the round trip.
4. **Q4 drift is within expectations.** HF vs Q4_K_M exact-match in the 60–85 %
   band is normal for 7–8B models; a drop below 40 % indicates a bad quantization
   (verify Q-type, verify GGUF metadata matches source architecture).
5. **Reproducibility.** Re-running each runner on the same prompts with the same
   seed must produce bit-identical outputs. If not, determinism is broken (CUDA
   non-determinism, llama.cpp thread-order non-determinism) and all subsequent
   claims about equivalence are weakened.
6. **Digest tracing.** The `digest.txt` file from §2.1 pins every downstream
   artifact to the source safetensors. A strong submission references the digest
   in the results report.

## 4. Rubric / review checklist

Score 0 / 1 / 2. Passing: ≥ 18 / 24.

| # | Item | Points |
|---|---|---|
| 1 | Base safetensors fetched and digest recorded | 2 |
| 2 | safetensors → GGUF-f16 conversion scripted and documented | 2 |
| 3 | GGUF-f16 → GGUF-Q4_K_M quantization scripted; file sizes recorded | 2 |
| 4 | safetensors → TRT-LLM engine built at matched dtype | 2 |
| 5 | Fixed prompt set and deterministic runners (temperature 0, fixed seed) | 2 |
| 6 | Four output JSONLs produced and compared | 2 |
| 7 | Comparison report shows exact-match % and first-divergence index per row | 2 |
| 8 | Equivalence pattern (tight f16-vs-f16, looser Q4) recovered and explained | 2 |
| 9 | Tokenizer identity verified across formats | 2 |
| 10 | Drift explanations tie back to causes (tokenizer, kernels, quantization) | 2 |
| 11 | Library and engine versions pinned in results | 2 |
| 12 | All scripts reproducible from clean clone | 2 |

## 5. Common mistakes

- **Converting with `--outtype q4_k_m` in one step.** llama.cpp's converter accepts
  quantization at convert time, but this conflates two transitions. Convert to
  `f16` first, then quantize — otherwise any divergence is impossible to attribute.
- **Tokenizer drift silently invalidating the comparison.** If HF loads a slow
  tokenizer and GGUF embeds a fast tokenizer with different whitespace handling,
  the token IDs diverge before the model does. Always diff a short prompt through
  both tokenizers before benchmarking.
- **Comparing TRT-LLM at FP16 to HF at BF16 (or vice versa).** The round trip only
  works when the dtype is held constant across formats. Pick one dtype and keep
  it everywhere for the equivalence pass.
- **Treating any divergence as a bug.** Q4_K_M divergence is expected — it is a
  lossy quantization. The validation goal is *bounded* divergence, not zero.
- **Running TRT-LLM with CUDA graphs on and off and reporting conflicting numbers.**
  CUDA graphs can change tensor-core kernel selection subtly. Pin the engine config
  and record it in the report.
- **Forgetting llama.cpp context sizing.** llama.cpp allocates KV up front for the
  configured context. Long prompts will be rejected at small `-c` values and the
  Q4_K_M row will have missing rows. Set `-c` ≥ the longest prompt you plan to run.
- **Shipping non-deterministic runners.** Some llama.cpp binaries have
  non-deterministic thread ordering at default settings. Set `--threads 1 --seed N`
  for a strict equivalence pass; relax for performance work only.
- **Rebuilding the TRT-LLM engine between runs and claiming equivalence.** The
  engine is sensitive to compile-time settings; changing `--max_batch_size` or
  CUDA toolkit version may select different kernels. Pin the engine build and
  record its hash alongside outputs.

## 6. References

- HuggingFace `safetensors` — format spec and Python API:
  [github.com/huggingface/safetensors](https://github.com/huggingface/safetensors)
  (practitioner implementation).
- llama.cpp project — GGUF format, `convert_hf_to_gguf.py`, `llama-quantize`,
  k-quants (`Q*_K_*`) descriptions:
  [github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp)
  (practitioner implementation; pin to the release used).
- NVIDIA TensorRT-LLM — `trtllm-build`, checkpoint converters, engine configuration
  (practitioner implementation; pin to the release used).
- HuggingFace Transformers — reference runner for `AutoModelForCausalLM.generate`
  with `do_sample=False` (practitioner implementation).
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — covers model-serialization and supply-chain considerations; the `safetensors`
  format is itself a response to the `pickle`-based code-execution risk category.
- [mitre-atlas](https://atlas.mitre.org/) — relevant for malicious-model-file
  threats across format conversions.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) — MAP and
  MEASURE functions motivate tracking digests, tokenizer identity, and dtype
  across every format transition as governance artifacts.
