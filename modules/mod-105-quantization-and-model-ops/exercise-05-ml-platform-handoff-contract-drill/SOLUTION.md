# Solution — Exercise 05: ML-Platform Handoff Contract Drill

> Paired learning file: [`lessons/mod-105-quantization-and-model-ops/exercises/exercise-05-ml-platform-handoff-contract-drill.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-105-quantization-and-model-ops/exercises/exercise-05-ml-platform-handoff-contract-drill.md)
> Module: `mod-105-quantization-and-model-ops`
> Type: design / cross-functional contract drill

## 1. Solution overview

The learner designs, drafts, and runs a drill of the **handoff contract** that
governs what the inference team accepts from the ML-platform / training team when a
new model (or a new quantized variant of an existing model) is pushed to production
serving. The contract is the interface between two engineering orgs that often have
incompatible incentives: the training team wants fast iteration and loose artifacts;
the inference team needs deterministic, debuggable, reproducible builds.

The deliverable has two parts:

**Part A — the contract.** A short, enforceable document that lists the artifacts,
metadata, and promises the training team delivers; what the inference team accepts
in return; and the escalation path when the contract is violated.

**Part B — the drill.** A scripted exercise (walkthrough or tabletop) in which a
realistic handoff is simulated. Participants verify the contract, deliberately
inject one or two realistic failures, and observe how the inference team detects,
diagnoses, and responds. The drill's output is a list of contract gaps surfaced
and a proposed revision.

The contract and drill together are a MANAGE and GOVERN artifact under
[nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework): they define
who owns which risk, how it is detected, and how it is communicated.

## 2. Implementation

Directory layout to produce alongside this `SOLUTION.md`:

```
exercise-05-ml-platform-handoff-contract-drill/
├── SOLUTION.md                         (this file)
├── contract/
│   ├── handoff-contract.md             # the contract itself
│   ├── model-card-template.md          # template the training team fills in
│   └── manifest.schema.json            # machine-readable artifact manifest
├── drill/
│   ├── scenario.md                     # drill scenario + injection script
│   ├── run-sheet.md                    # minute-by-minute script for facilitator
│   ├── checklist.md                    # participant handoff-verification checks
│   └── debrief-template.md             # post-drill output
└── results/
    └── drill-report-template.md
```

### 2.1 The contract (`handoff-contract.md`)

A strong contract is **short**, **enumerated**, and **enforceable** — each clause
must correspond to a thing that can be automatically or manually checked. Vague
promises ("the model will be high quality") are worse than no promise at all
because they create ambiguous ownership.

Required sections:

#### 2.1.1 Scope and parties

- Covered artifacts: base model checkpoints and their quantized variants (FP8, AWQ,
  GPTQ, GGUF, TRT-LLM engine inputs).
- Parties: training-team owner (name or rotation), inference-team owner (name or
  rotation), model-registry owner.
- Out of scope: safety / red-team review (separate contract), latency SLO (separate
  contract), rollout schedule (separate contract).

#### 2.1.2 Artifact manifest

Every handoff is accompanied by a machine-readable manifest. A reference schema:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "required": [
    "model_name", "version", "base_model", "artifact",
    "training", "quantization", "eval", "provenance", "owner"
  ],
  "properties": {
    "model_name":   {"type": "string"},
    "version":      {"type": "string", "pattern": "^\\d+\\.\\d+\\.\\d+$"},
    "base_model":   {"type": "string", "description": "upstream model id + digest"},
    "artifact": {
      "type": "object",
      "required": ["format", "digest", "size_bytes", "uri"],
      "properties": {
        "format": {"enum": ["safetensors", "gguf", "trt_llm_ckpt", "trt_llm_engine"]},
        "digest": {"type": "string", "description": "sha256 of the artifact bytes"},
        "size_bytes": {"type": "integer"},
        "uri":    {"type": "string", "format": "uri"}
      }
    },
    "training": {
      "type": "object",
      "required": ["dataset_refs", "framework", "git_sha", "finished_at"],
      "properties": {
        "dataset_refs": {"type": "array", "items": {"type": "string"}},
        "framework":    {"type": "string"},
        "git_sha":      {"type": "string"},
        "finished_at":  {"type": "string", "format": "date-time"}
      }
    },
    "quantization": {
      "oneOf": [
        {"type": "null"},
        {
          "type": "object",
          "required": ["method", "bits", "library", "library_version", "calibration"],
          "properties": {
            "method":          {"enum": ["fp8", "awq", "gptq", "gguf_k"]},
            "bits":            {"type": "integer"},
            "library":         {"type": "string"},
            "library_version": {"type": "string"},
            "calibration": {
              "type": "object",
              "required": ["dataset", "samples"],
              "properties": {
                "dataset": {"type": "string"},
                "samples": {"type": "integer"}
              }
            }
          }
        }
      ]
    },
    "eval": {
      "type": "object",
      "required": ["suites"],
      "properties": {
        "suites": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["name", "metric", "score", "n", "git_sha"],
            "properties": {
              "name":    {"type": "string"},
              "metric":  {"type": "string"},
              "score":   {"type": "number"},
              "n":       {"type": "integer"},
              "git_sha": {"type": "string"}
            }
          }
        }
      }
    },
    "provenance": {
      "type": "object",
      "required": ["signed_by", "signature"],
      "properties": {
        "signed_by": {"type": "string"},
        "signature": {"type": "string", "description": "detached signature over the manifest"}
      }
    },
    "owner": {
      "type": "object",
      "required": ["team", "email", "oncall"],
      "properties": {
        "team":   {"type": "string"},
        "email":  {"type": "string", "format": "email"},
        "oncall": {"type": "string", "description": "paging destination"}
      }
    }
  }
}
```

#### 2.1.3 Pre-handoff checks the training team must pass

- **Digest and size.** Artifact `digest` matches a recomputed SHA-256 of the
  uploaded blob. `size_bytes` matches the registry record. Mismatch = bounce.
- **Tokenizer compatibility.** Tokenizer bundled with the artifact matches the
  base-model tokenizer vocabulary, special tokens, and chat template (if any).
- **Format self-check.** For GGUF, `gguf_dump` runs cleanly. For safetensors,
  `safetensors.safe_open` succeeds and tensor count matches the model's expected
  parameter block count. For TRT-LLM checkpoint, the included `config.json`
  deserializes against the pinned TRT-LLM version.
- **Training-side eval results.** At minimum one perplexity holdout and one
  task eval, both stamped with the eval harness's git SHA. Eval scores below a
  published floor (e.g. ppl drift > 10 % vs base) bounce before inference receives
  the handoff at all.
- **Signature.** Manifest is signed with a key enrolled in the registry's trust
  store. An unsigned manifest cannot be accepted.

#### 2.1.4 Post-handoff checks the inference team runs (the receiving gate)

- **Accuracy regression gate** (Exercise 04) against the inference team's golden
  eval set, baseline = currently-deployed model, candidate = handed-off artifact.
  Hard-fail blocks promotion.
- **Shape and dtype realization.** Candidate loads into the serving engine
  (vLLM / TRT-LLM / llama.cpp) at the dtype the manifest claims. Any silent
  dtype fallback (FP8 → FP16, INT4 → INT8) is a bounce.
- **Smoke latency.** TTFT and tokens/s on a fixed prompt set stay within a documented
  tolerance of the prior version. A quantized variant that is slower than the
  baseline it replaces is often a sign of a kernel-support mismatch and warrants
  investigation.
- **Deterministic reproduction.** The receiving gate re-runs at least one
  training-side eval and expects the score to agree within tolerance. Divergence
  indicates environment skew and is a handoff problem, not a model problem.

#### 2.1.5 Service-level promises

The contract makes small, verifiable promises in both directions.

**Training team to inference team:**
- Lead time: new model handed off ≥ T business days before planned promotion
  (typical T = 3).
- Backfill: if the handoff is rejected, the training team provides a fix or
  rollback within T' business days.
- No silent updates: artifacts are immutable; a new model is a new version.
  Re-uploading under the same version is a contract violation.

**Inference team to training team:**
- Gate turnaround: receiving-gate verdict is posted within G hours of handoff
  (typical G = 24).
- Reproducibility: the receiving gate is deterministic and bit-for-bit reproducible
  on the artifacts delivered.
- Feedback detail: a gate failure returns a machine-readable verdict (Exercise 04's
  `verdict.json`) plus human-readable report, not just "failed".

#### 2.1.6 Escalation

- Minor failures (eval delta within soft tolerance): comment on the handoff PR;
  training team acknowledges within one business day.
- Hard-fail or signature failure: page the training-team owner listed in the
  manifest's `owner.oncall`. If the on-call does not respond within P minutes
  (typical P = 60), escalate to the ML-platform team lead.
- Repeated hard-fails within a rolling window (e.g. 3 in 30 days): trigger a
  post-mortem across both teams; contract revision is on the table.

### 2.2 Drill design

A drill is a scripted rehearsal. It costs an hour and surfaces contract gaps that
would otherwise be found in production. A good drill has three phases.

#### 2.2.1 Setup (10 min)

- Convene training-team owner, inference-team owner, and a facilitator.
- Facilitator distributes `scenario.md`, which describes the model being "handed off"
  (name, size, intended change) and the business context (go-live date, product
  team, SLO).
- Facilitator confirms participants have access to the registry, CI, and paging
  system.

#### 2.2.2 Run (40 min)

The facilitator plays the role of the training team's submission system and
delivers an artifact bundle. Participants run the checklist end to end.

An example scenario script with injected defects:

```markdown
# scenario.md
Model: "llama3-8b-support-rag v1.3.0" (quantized variant: AWQ 4-bit, group 128).
Business context: replaces v1.2.0 in production, planned promotion in 3 business
days. Traffic: 400 QPS at peak. Current SLO: TTFT p95 < 900 ms, tokens/s/replica
> 60.

# What the training team delivers:
- manifest.json (signed)
- model.safetensors.tar.gz
- README.md

# What the training team DID NOT deliver (deliberate omissions):
- The calibration-dataset reference in `quantization.calibration.dataset` is set
  to "internal-rag-logs" but the string does not resolve to any registered
  dataset — opaque to inference.
- `eval.suites` contains only perplexity; no downstream task eval. (Contract says
  at least one of each.)

# Injected defect to surface during the receiving gate:
- The AWQ checkpoint was quantized with `q_group_size=64` (not 128 as stated in
  the manifest). The receiving gate's shape-realization check must catch this.
```

#### 2.2.3 Debrief (10 min)

Facilitator leads a structured recap:

- Which contract checks caught which defect? Which defects slipped through?
- Were escalation paths clear? Did the on-call rotation resolve the paged defect?
- What is one proposed revision to the contract?

The debrief output lands in `results/drill-report-template.md` and feeds the next
contract review.

### 2.3 The model-card template

A model card accompanies every handoff and is the long-form artifact that pairs
with the machine-readable manifest. It is the document a reviewer reads during a
tabletop drill. A minimal structure:

```markdown
# Model card — <model_name> <version>

## Identity
- Model name, version, base model + digest, quantization method + settings.

## Intended use
- Task scope, deployment product, expected traffic shape, do-not-use list.

## Training
- Datasets (names, dates, licenses), framework + version, training compute,
  training code git SHA.

## Quantization (if quantized)
- Method, bits, group size, calibration dataset reference and sample count,
  library + version.

## Evaluation
- Eval suites, metrics, scores, n, eval harness git SHA. Pass / fail against
  the training team's internal floor.

## Known risks
- Toxicity / safety eval summary (link to safety-team report).
- Hallucination / jailbreak observations.
- Prompt-injection or adversarial-input known failure modes
  ([owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  and [mitre-atlas](https://atlas.mitre.org/) references as applicable).

## Change log
- What changed vs the prior version; why.

## Owner and contacts
- Training-team contact, inference-team contact, paging destinations.
```

The card is intentionally short (two to four pages). A card that is the length of a
research paper is a card nobody reads; a card that fits on two pages gets scanned
before every promotion.

## 3. Validation steps

A graded drill submission is validated by running the drill with a real cross-team
pair and recording the outputs. Specific checks:

1. **Manifest schema is complete and validates.** The provided `manifest.json`
   example validates against `manifest.schema.json`. A manifest missing any
   required field is rejected in the drill and documented.
2. **At least one defect is injected and at least one defect is detected.** The
   drill script injects two defects (as in §2.2.2); the checklist detects both via
   signature, schema, or receiving-gate failure. A drill where every defect slips
   through is a real problem; a drill where no defects were injected has not
   exercised the contract.
3. **Escalation path is walked.** The on-call listed in the manifest's `owner`
   block is paged (or the page is simulated to the real on-call rotation). The
   rotation acknowledges within the contract's promised window. If not, this is a
   contract gap and is recorded in the debrief.
4. **Cross-team artifacts land in the right places.** The verdict JSON from the
   receiving gate is archived (see Exercise 04 §2.6). The model card is linked
   from the model registry entry. The drill report is filed in the team's ops
   doc repository.
5. **Debrief produces at least one concrete revision.** No drill is wasted — every
   drill produces a contract diff. Even if the diff is "no changes required", the
   rationale is recorded.
6. **Separation of concerns verified.** The drill confirms that safety / red-team
   review and rollout scheduling live outside this contract and have their own
   owners. A drill that conflates the three contracts has a scope defect to fix.

## 4. Rubric / review checklist

Score 0 / 1 / 2. Passing: ≥ 20 / 28.

| # | Item | Points |
|---|---|---|
| 1 | Contract is short, enumerated, and enforceable | 2 |
| 2 | Artifact manifest schema is complete and validates | 2 |
| 3 | Pre-handoff checks (digest, tokenizer, format, eval, signature) enumerated | 2 |
| 4 | Post-handoff receiving gate ties to the Exercise 04 accuracy gate | 2 |
| 5 | Service-level promises are concrete (lead times, turnaround, paging windows) | 2 |
| 6 | Escalation path is explicit, with rotation and timeouts | 2 |
| 7 | Scope is bounded — safety and rollout contracts are out of scope and named | 2 |
| 8 | Drill scenario includes at least two realistic injected defects | 2 |
| 9 | Checklist detects both injected defects during the drill run | 2 |
| 10 | Model card template ships with the contract | 2 |
| 11 | Provenance / signing step present and tied to a registry trust store | 2 |
| 12 | Debrief template produces a concrete revision list | 2 |
| 13 | Contract names owners / rotations explicitly, not "whoever is available" | 2 |
| 14 | Contract + drill are tied to NIST AI RMF MANAGE / GOVERN functions in writing | 2 |

## 5. Common mistakes

- **The contract is a wiki page, not a manifest.** Prose is necessary; machine-
  checkable fields are necessary too. A contract that cannot be programmatically
  verified is never enforced evenly.
- **Vague "quality" promises.** "The model is production-ready" is not a contract
  clause. Replace with specific eval thresholds and a signature.
- **Unsigned manifests.** Without a signature the inference team has no evidence
  of origin; any pipeline step that writes to the registry can inject an
  artifact under any team's name.
- **Treating the training team's eval as sufficient.** Training evals use the
  training team's harness, framework, and environment. Inference re-runs at least
  one eval to prove environment parity.
- **No immutability.** Versions must not be re-uploaded. The training team
  publishes `v1.3.1` if they changed something, never re-publishes `v1.3.0`.
- **Combining contracts.** Mixing quantization handoff with safety review and
  rollout scheduling creates ambiguous ownership. Each contract has one owning
  pair of teams and one escalation path.
- **Drill is never run.** A drafted contract that is never exercised degrades
  quickly; teams do not notice the clause that would have caught a real incident.
  Schedule the drill quarterly at a minimum.
- **No rotation.** Listing a specific person as the on-call owner creates a single
  point of failure. Owners are *rotations* with paging targets, not individuals.
- **No scope statement.** Without an explicit "out of scope" list, the contract is
  dragged into every adjacent decision and the owning teams burn out.
- **Model card buried in a hundred-page PDF.** If reviewers do not read the card
  before promotion, it is not an operational artifact. Two to four pages, in
  Markdown, next to the manifest.

## 6. References

- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) — the
  GOVERN and MANAGE functions are directly implemented by this contract: role
  clarity, escalation paths, documented hand-offs, archived artifacts.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — informs the model-supply-chain and integrity-related checks in the pre-handoff
  list; model cards reference OWASP findings when applicable.
- [mitre-atlas](https://atlas.mitre.org/) — referenced in the model card's "Known
  risks" section for adversarial / supply-chain techniques observed against the
  model class.
- HuggingFace model-card guidance — general structure for the companion model
  card (practitioner implementation).
- Sigstore / cosign and in-toto — reference implementations for the signing /
  provenance clause (practitioner implementation).
- Related internal artifacts:
  [Exercise 04 — Accuracy Regression Gate](../exercise-04-accuracy-regression-gate-authoring/SOLUTION.md)
  for the receiving-gate step and verdict schema.
