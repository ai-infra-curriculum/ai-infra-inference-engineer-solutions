# Solution — Exercise 04: Accuracy Regression Gate Authoring

> Paired learning file: [`lessons/mod-105-quantization-and-model-ops/exercises/exercise-04-accuracy-regression-gate-authoring.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-105-quantization-and-model-ops/exercises/exercise-04-accuracy-regression-gate-authoring.md)
> Module: `mod-105-quantization-and-model-ops`
> Type: design / implementation — CI quality gate

## 1. Solution overview

The learner designs and implements the **accuracy regression gate** that sits between
a candidate quantized checkpoint and production. The gate is the policy artifact that
says "this FP8 / AWQ / GPTQ / GGUF build is close enough to the FP16 baseline to
ship, or is not, and here is why." Without it, quantization operations are an open
loop and regressions are discovered by users.

A complete submission contains:

1. A **gate specification** (what metrics, which eval sets, what thresholds, what
   happens on failure) committed as a human-readable document or `gate.yaml`.
2. A **runner** that executes the eval(s) against the candidate checkpoint and emits
   a machine-parseable verdict.
3. A **verdict schema** and a **CI integration** (GitHub Actions, GitLab CI, or
   equivalent) that blocks a merge or deploy when the gate fails.
4. A **governance artifact**: a short report produced on every run, archived, and
   linked to the model version in a registry. This is the MEASURE-function
   evidence under NIST AI RMF.

**Why "regression" and not just "accuracy"?** Absolute scores on open benchmarks are
not what production cares about. What production cares about is: *does this
candidate score at least as well as the baseline it is replacing, on the eval sets
the business cares about, within a documented tolerance band?* Everything in the
gate derives from that framing.

**Scope.** The gate is specifically for *model artifact* regressions — quantization,
re-quantization, re-tokenization, format conversions. It is not a replacement for
pre-training eval or safety eval; those live in different gates owned by different
teams. The handoff from eval owners to this gate is the subject of
[Exercise 05](../exercise-05-ml-platform-handoff-contract-drill/SOLUTION.md).

## 2. Implementation

Directory layout to produce alongside this `SOLUTION.md`:

```
exercise-04-accuracy-regression-gate-authoring/
├── SOLUTION.md                 (this file)
├── gate.yaml                   # gate specification (what/how/threshold)
├── eval_sets/
│   ├── golden_short.jsonl      # 200–500 fixed greedy prompts + expected outputs
│   ├── golden_structured.jsonl # JSON-mode / tool-call golden set
│   └── task_bench.jsonl        # downstream task sample (e.g. MMLU subset)
├── runner/
│   ├── run_gate.py             # CLI: --candidate --baseline → verdict.json
│   ├── metrics.py              # exact-match, ppl, task score, rouge-L, etc.
│   └── schemas.py              # verdict schema (JSON Schema)
├── ci/
│   └── gate.yml                # GitHub Actions workflow (reference)
└── results/
    └── verdict_template.json
```

### 2.1 Gate specification (`gate.yaml`)

The specification is the contract. Everything the runner does should be derivable
from this file.

```yaml
# gate.yaml
version: 1
name: quantization-accuracy-gate
# What is being compared:
baseline:
  checkpoint: "registry://models/llama3-8b-instruct/fp16@sha256:..."
  engine: "vllm"
  engine_version: "0.6.3"
  dtype: "bfloat16"
candidate:
  # Filled in per CI run; the runner accepts --candidate-ref as a CLI flag.
  checkpoint: null
  engine: "vllm"
  engine_version: "0.6.3"
  dtype: null  # recorded from the candidate's metadata

# Shared decode config for every eval. Deterministic — no sampling:
decoding:
  temperature: 0.0
  top_p: 1.0
  max_tokens: 256
  seed: 42

# Eval sets and metrics:
evals:
  - name: golden_short
    path: eval_sets/golden_short.jsonl
    metric: exact_match
    size: 200
    threshold:
      # Candidate must match the baseline's exact-match rate within tolerance
      kind: relative_delta
      direction: not_worse_than
      tolerance: -0.02  # candidate may be at most 2 percentage points worse
    severity: hard  # failure blocks the deploy

  - name: golden_structured
    path: eval_sets/golden_structured.jsonl
    metric: json_schema_valid
    size: 100
    threshold:
      kind: absolute
      min_value: 0.98
    severity: hard

  - name: perplexity_holdout
    path: eval_sets/ppl_holdout.txt
    metric: perplexity
    threshold:
      kind: relative_delta
      direction: not_worse_than
      tolerance: 0.02   # ≤ 2 % relative ppl increase
    severity: hard

  - name: task_mmlu_sample
    path: eval_sets/task_bench.jsonl
    metric: task_score
    size: 500
    threshold:
      kind: relative_delta
      direction: not_worse_than
      tolerance: -0.02  # ≤ 2 points absolute drop
    severity: soft  # failure warns but does not block

# What to do on failure:
on_failure:
  hard:
    - block_merge
    - page_owner: "model-ops"
    - attach_report_to_pr
  soft:
    - comment_on_pr
    - attach_report_to_pr

# Governance:
report:
  archive_to: "s3://model-registry/accuracy-reports/"
  retention_days: 365
```

Key design choices to call out:

- **Baseline is explicit and pinned**, not "the previous version". A moving baseline
  defeats regression detection. Promoting a new baseline is its own PR, with
  separate review.
- **Metrics are named and versioned.** Any change to the metric implementation
  bumps `version:`; stale reports are re-runnable against the exact rule set that
  produced the original verdict.
- **Hard vs soft severity.** A hard failure blocks the deploy; a soft failure
  surfaces a warning but does not. Downstream task evals typically start as `soft`
  while their variance is being characterized and are promoted to `hard` once the
  team is confident in the floor.
- **Tolerance direction.** `not_worse_than` is the standard; you do not want a
  symmetric band because a candidate scoring *better* than baseline is not a
  regression — it should be accepted (though reviewers should ask why).
- **Deterministic decode.** `temperature=0` and a fixed seed; no sampling. Sampling
  turns every comparison into a noisy estimator and requires large sample sizes to
  get a usable band. For quantization regressions, greedy comparisons are both
  tighter and cheaper.

### 2.2 Golden eval set construction

Three sets, each with a specific job:

- **`golden_short`** — 200–500 fixed `(prompt, expected_output)` pairs curated from
  historical production traffic. Pairs should cover common intents, structured
  output, refusal, and a small fraction of adversarial inputs. The *expected output*
  is what the baseline model deterministically produces at `temperature=0`; the
  candidate is scored against **that**, not a human-written answer, because the
  gate is a regression gate and the baseline is the ground truth.
- **`golden_structured`** — 100 JSON-mode / tool-call prompts; the metric is
  schema validity, not string match. Quantization occasionally regresses structured
  output more than open-ended text because the model's confidence margin at
  structural tokens is often small.
- **`task_bench`** — a fixed 500-item subset of a published eval (MMLU, HumanEval,
  or a domain benchmark). The subset is sampled once and pinned; drifting benchmark
  subsets destroys longitudinal comparability.

Strong submissions call out:

- Private holdouts must not leak into training. If the base model was trained on
  public data, assume all public evals are partially contaminated and use a private
  golden set as the primary gate.
- The golden set is a living artifact. Add new pairs as production surfaces new
  intents; rotate stale pairs after reviewing. Rotation is its own PR.

### 2.3 Metrics

Keep implementations small and inspectable. Every metric must be deterministic
given the eval inputs and decoding config.

```python
# runner/metrics.py (excerpts)

def exact_match(candidate_outputs, expected_outputs) -> float:
    assert len(candidate_outputs) == len(expected_outputs)
    return sum(1 for c, e in zip(candidate_outputs, expected_outputs)
               if c.strip() == e.strip()) / len(expected_outputs)

def json_schema_valid(candidate_outputs, schemas) -> float:
    import jsonschema, json
    ok = 0
    for out, schema in zip(candidate_outputs, schemas):
        try:
            jsonschema.validate(json.loads(out), schema)
            ok += 1
        except Exception:
            pass
    return ok / len(candidate_outputs)

def perplexity(logprobs_per_token) -> float:
    import math
    total = sum(logprobs_per_token)
    n = len(logprobs_per_token)
    return math.exp(-total / n) if n else float("inf")
```

A subtle but important point: **logits-based metrics (perplexity) and
generation-based metrics (exact-match, task score) require different engine modes.**
The runner must surface both, and any serving engine without an evaluation path
(logprobs API) cannot be the source for the perplexity metric. vLLM and TRT-LLM
both expose logprobs for prompt tokens; use that endpoint.

### 2.4 Runner

The runner is a CLI that:

1. Loads `gate.yaml` and overrides `candidate.checkpoint` from `--candidate`.
2. Loads both baseline and candidate endpoints (or spins up temporary servers).
3. For each eval, runs the shared prompt set through both endpoints, computes the
   metric for each, computes the delta.
4. Compares delta against threshold; records pass/fail per eval.
5. Aggregates to a top-level verdict: hard-fail if any `severity: hard` eval fails,
   soft-fail if only soft evals fail, pass otherwise.
6. Writes `verdict.json` and a human-readable `report.md`.

```python
# runner/run_gate.py (sketch)

def main():
    args = parse_args()
    cfg = load_yaml(args.gate)
    cfg["candidate"]["checkpoint"] = args.candidate

    verdict = {
        "gate_version": cfg["version"],
        "baseline": cfg["baseline"],
        "candidate": cfg["candidate"],
        "evals": [],
        "verdict": "pending",
    }

    hard_fail = False
    soft_fail = False
    for eval_cfg in cfg["evals"]:
        baseline_metric = run_eval(cfg["baseline"], eval_cfg, cfg["decoding"])
        candidate_metric = run_eval(cfg["candidate"], eval_cfg, cfg["decoding"])
        result = evaluate_threshold(baseline_metric, candidate_metric, eval_cfg["threshold"])

        verdict["evals"].append({
            "name": eval_cfg["name"],
            "metric": eval_cfg["metric"],
            "baseline": baseline_metric,
            "candidate": candidate_metric,
            "threshold": eval_cfg["threshold"],
            "passed": result.passed,
            "detail": result.detail,
            "severity": eval_cfg["severity"],
        })
        if not result.passed:
            if eval_cfg["severity"] == "hard":
                hard_fail = True
            else:
                soft_fail = True

    if hard_fail:
        verdict["verdict"] = "hard_fail"
    elif soft_fail:
        verdict["verdict"] = "soft_fail"
    else:
        verdict["verdict"] = "pass"

    write_json(args.out, verdict)
    write_report(args.report, verdict)
    sys.exit(0 if verdict["verdict"] != "hard_fail" else 1)
```

### 2.5 Verdict schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": ["gate_version", "baseline", "candidate", "evals", "verdict"],
  "properties": {
    "gate_version": {"type": "integer"},
    "baseline": {"type": "object"},
    "candidate": {"type": "object"},
    "evals": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["name", "metric", "baseline", "candidate", "passed", "severity"],
        "properties": {
          "name": {"type": "string"},
          "metric": {"type": "string"},
          "baseline": {"type": "number"},
          "candidate": {"type": "number"},
          "passed": {"type": "boolean"},
          "severity": {"enum": ["hard", "soft"]},
          "detail": {"type": "string"}
        }
      }
    },
    "verdict": {"enum": ["pass", "soft_fail", "hard_fail"]}
  }
}
```

The schema is the contract between the gate and every downstream consumer (CI,
dashboards, model registry). Breaking changes bump `gate_version`.

### 2.6 CI integration

```yaml
# ci/gate.yml (GitHub Actions excerpt)
name: quantization-accuracy-gate
on:
  pull_request:
    paths:
      - "models/**"
      - "quantize/**"

jobs:
  gate:
    runs-on: [self-hosted, gpu]
    steps:
      - uses: actions/checkout@v4
      - name: Resolve candidate
        id: cand
        run: echo "ref=$(cat models/CANDIDATE)" >> "$GITHUB_OUTPUT"
      - name: Run gate
        run: |
          python runner/run_gate.py \
            --gate gate.yaml \
            --candidate "${{ steps.cand.outputs.ref }}" \
            --out verdict.json \
            --report report.md
      - name: Archive verdict
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: accuracy-verdict
          path: |
            verdict.json
            report.md
      - name: Comment on PR
        if: always()
        uses: actions/github-script@v7
        with:
          script: |
            const body = require("fs").readFileSync("report.md", "utf8");
            github.rest.issues.createComment({...context.repo, issue_number: context.issue.number, body});
```

Points to capture:

- **Self-hosted GPU runner.** Public GitHub runners do not have the GPU needed to
  stand up vLLM / TRT-LLM. The gate requires a dedicated runner pool.
- **Artifact every run.** Even passing runs are archived — governance requires the
  record, not just the failures.
- **Comment on PR** is the social half of the gate. The report appears in the PR
  review flow so reviewers can see the regression details, not just a red check.

## 3. Validation steps

A graded submission must demonstrate the gate in operation. Specific checks:

1. **Determinism.** Run the gate twice with the same baseline and candidate; both
   verdicts must be byte-identical. Any non-determinism in the runner is a bug.
2. **Known-good candidate passes.** Run the gate with `candidate = baseline`. All
   metrics should match baseline to within floating-point noise and the verdict
   should be `pass` with zero deltas.
3. **Known-bad candidate hard-fails.** Deliberately produce a broken candidate
   (for example, a Q3 quant of an 8B model, which commonly loses 5–10 points on
   downstream evals) and confirm the gate returns `hard_fail` with a report that
   names the failing eval and its delta.
4. **Soft vs hard distinction works.** Produce a candidate that passes all hard
   evals but drops the task benchmark by just over tolerance; verify the verdict
   is `soft_fail` and CI does not block.
5. **Verdict matches schema.** Run the verdict through the JSON Schema; any schema
   violation is a runner bug.
6. **Report is actionable.** A reviewer unfamiliar with the model can tell, from
   the report alone, (a) which eval failed, (b) the baseline/candidate numbers,
   (c) by how much, and (d) which person or team to contact. If any of these are
   missing, the report needs to be revised.
7. **Reproducibility.** Running the gate on the same baseline + candidate from a
   clean checkout, two weeks later, must produce the same verdict. The baseline
   checkpoint must be immutably referenced (digest-pinned), engine versions must
   be locked, eval sets must be versioned.
8. **NIST RMF traceability.** Each `verdict.json` must be retrievable from the
   model registry by model version. Spot-check a historical artifact by ID.

## 4. Rubric / review checklist

Score 0 / 1 / 2. Passing: ≥ 20 / 28.

| # | Item | Points |
|---|---|---|
| 1 | `gate.yaml` schema is complete and versioned | 2 |
| 2 | Baseline is digest-pinned, not a moving reference | 2 |
| 3 | At least three eval sets covering greedy, structured, and task | 2 |
| 4 | Thresholds documented with direction (`not_worse_than`) and tolerance | 2 |
| 5 | Hard vs soft severity rationale explained | 2 |
| 6 | Runner emits a schema-conforming `verdict.json` | 2 |
| 7 | Runner emits a human-readable report with named owners | 2 |
| 8 | CI workflow blocks the merge on `hard_fail`, not just warns | 2 |
| 9 | Deterministic decode (temperature 0, fixed seed, no sampling) | 2 |
| 10 | Known-good candidate test case passes | 2 |
| 11 | Known-bad candidate test case hard-fails with correct detail | 2 |
| 12 | Artifact archival (S3 or equivalent) with retention set | 2 |
| 13 | Metric implementations are inspectable and small (< 50 LoC each) | 2 |
| 14 | Engine and library versions pinned in both runner and CI | 2 |

## 5. Common mistakes

- **Treating "accuracy" as a scalar.** A single score hides regressions in subsets.
  Multiple evals with different severities is the whole point.
- **Letting the baseline drift.** "Current production" is not a baseline — it is
  moving. Pin baseline by digest and promote intentionally.
- **Sampling in the evaluation.** `temperature > 0` turns every comparison into a
  noisy estimator; you either need huge n or you accept false positives. Greedy
  decode is strictly tighter for regression gates.
- **No private holdout.** Public evals are often contaminated in base models. Rely
  on at least one private golden set that cannot have leaked into pretraining.
- **Making every eval a hard gate from day one.** Downstream tasks are noisy.
  Promote them from soft to hard once you have confidence in their floor, not
  before.
- **Runner reads from `main`.** The runner must accept a candidate ref explicitly;
  reading from a moving branch destroys reproducibility.
- **No archival.** A verdict that is not persisted cannot support audit. Every
  run — pass or fail — is archived.
- **Mixing accuracy and safety gates.** Safety eval (toxicity, refusal, jailbreak)
  is a different gate owned by a different team. Combining them pressures hard-fail
  thresholds in both directions and creates ownership ambiguity.
- **Treating "exact-match equals baseline" as the criterion.** Quantization
  deliberately perturbs outputs; a candidate that is bitwise identical to the
  baseline is almost certainly misconfigured (no quantization took effect).
- **Forgetting the perplexity / generation mode distinction.** The engine must
  expose a logprobs path for perplexity; some deployments disable it by default.

## 6. References

- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) — the
  MEASURE function requires traceable, versioned measurement of candidate model
  performance; this gate is the concrete MEASURE artifact for quantization work.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — model-supply-chain and integrity categories motivate pinning candidate and
  baseline by digest.
- [mitre-atlas](https://atlas.mitre.org/) — relevant when a regression is traced to
  a tampered / malicious candidate; the gate's archival artifacts support
  post-hoc attribution.
- vLLM / TRT-LLM documentation — logprobs endpoints used by the perplexity path
  (practitioner implementation).
- JSON Schema specification — used for verdict schema validation:
  [json-schema.org](https://json-schema.org/).
