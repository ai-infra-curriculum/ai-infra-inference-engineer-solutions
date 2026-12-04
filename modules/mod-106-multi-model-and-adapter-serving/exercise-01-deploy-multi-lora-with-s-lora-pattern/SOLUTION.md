# Solution — Exercise 01: Deploy Multi-LoRA with the S-LoRA Pattern

> Paired learning file: [`lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-01-deploy-multi-lora-with-s-lora-pattern.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-01-deploy-multi-lora-with-s-lora-pattern.md)
> Module: `mod-106-multi-model-and-adapter-serving`
> Type: implementation / serving walkthrough

## 1. Solution overview

The learner serves **many LoRA adapters off a single base model** using the
**S-LoRA** pattern — one base-model weight set resident on the GPU, adapter
weights paged into a separate HBM pool, and a batched kernel that applies
different adapters to different requests in the same decode step. The
production-shaped way to deliver this on today's open stack is the vLLM
`multi-lora` feature, which is the engine implementation that follows the
S-LoRA paper's design.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Adapter catalogue | `adapters.yaml` + registry layout | At least three LoRA adapters named, versioned, pinned to a base model, and resolvable to a storage URI |
| B — Serving config | vLLM launch command + `values.yaml` | `--enable-lora`, `--max-loras`, `--max-lora-rank`, `--max-cpu-loras`, base-model revision all pinned; no `latest` tags |
| C — Request-path contract | OpenAPI/schema excerpt | `model` field names `base:adapter` or an adapter alias; unknown adapter returns 404; mis-ranked adapter returns 400 |
| D — Load / unload path | API calls + logs | Adapter added at runtime appears in `/v1/models`; adapter removed stops accepting traffic and frees its HBM slot |
| E — Mixed-batch demonstration | Load-test script + trace | Three adapters served in one batched decode step; per-adapter latency / acceptance recorded; base-model GPU state unchanged by adapter churn |

The pattern this exercise teaches:

- **One base model, many adapters.** The base weights are loaded once; each
  adapter is a small low-rank update (`A @ B`, rank typically 8–64).
- **Adapters live in their own memory pool.** HBM-resident slots are capped
  (`--max-loras`); the remainder is paged from CPU host memory on demand.
- **Decode steps are heterogeneous.** A single batched forward pass applies
  different adapters to different requests via a per-row adapter index; the
  base matmul is shared, the LoRA delta is gathered per row.

Keep the base-model revision, each adapter's version, and the serving engine
version pinned in version control — adapter metadata is a supply-chain
surface (see §6 references to [owasp-ml-top-10] and [mitre-atlas]).

### Why S-LoRA is the right shape

Three alternative shapes exist for serving many fine-tunes; all three
collapse under production load:

1. **One engine per adapter.** Every adapter loads the full base-model
   weights again. Memory cost scales with the number of adapters, not the
   number of concurrent requests. At > ~5 adapters this is cost-infeasible
   for 7B+ models.
2. **Merge each adapter into its own merged checkpoint.** You lose the
   ability to serve adapters that arrive after deployment; every new
   adapter is a full deploy.
3. **Base + online CPU apply.** The adapter is applied in Python per
   request. Decode latency regresses by 10× or more; batching collapses.

S-LoRA (Sheng et al., 2023) resolves this by (a) keeping the base in HBM
once, (b) paging adapters into a bounded HBM slot pool with a custom
gather-matmul kernel, and (c) batching **across** adapters so different
adapters land in the same scheduler step. vLLM's `multi-lora` implementation
is the production-grade embodiment; this exercise deploys it.

## 2. Implementation — worked walkthrough

### 2.1 Adapter catalogue (artefact A)

The catalogue is the source of truth for what the engine will serve. Keep
it in-repo, review-gated, and signed:

```yaml
# adapters.yaml
base_model:
  name: meta-llama/Meta-Llama-3-8B-Instruct
  revision: "<pinned-commit-sha>"   # pin to the exact HF revision, not a tag
  dtype: bfloat16

adapters:
  - alias: support-tier-1
    version: "2026.11.03-r1"
    storage_uri: s3://adapters-prod/support-tier-1/2026.11.03-r1/
    rank: 16
    sha256: "<hex>"
    owner: support-platform@
    base_pin: meta-llama/Meta-Llama-3-8B-Instruct@<pinned-commit-sha>

  - alias: sql-coder
    version: "2026.10.21-r3"
    storage_uri: s3://adapters-prod/sql-coder/2026.10.21-r3/
    rank: 32
    sha256: "<hex>"
    owner: data-platform@
    base_pin: meta-llama/Meta-Llama-3-8B-Instruct@<pinned-commit-sha>

  - alias: safety-filter
    version: "2026.11.18-r2"
    storage_uri: s3://adapters-prod/safety-filter/2026.11.18-r2/
    rank: 8
    sha256: "<hex>"
    owner: trust-and-safety@
    base_pin: meta-llama/Meta-Llama-3-8B-Instruct@<pinned-commit-sha>
```

Non-negotiables:

- **`base_pin` on every adapter.** An adapter is trained against an exact
  base-model revision; serving it under a different base silently produces
  garbage. Mismatched pins are a 400 at admission (see §2.3).
- **`sha256`.** Adapter files are small enough that the loader can verify
  them on every load. Supply-chain tampering (OWASP ML Top 10 — ML05 model
  tampering surface; MITRE ATLAS `AML.T0010` supply chain) is cheap to
  detect here and expensive to detect later.
- **`rank`.** The serving engine's `--max-lora-rank` must be ≥ the maximum
  rank across all enabled adapters. A rank-32 adapter rejects on an engine
  configured for rank-16.
- **`version` is immutable.** Re-releasing the same version to a new file
  violates the pin. New file → new version.

### 2.2 Serving config (artefact B)

The vLLM OpenAI-compatible server can be launched with multiple LoRAs. The
command below is the canonical shape; adjust `--max-loras` based on memory
budget (each slot holds one HBM-resident adapter).

```bash
# serve.sh
set -euo pipefail

BASE_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
BASE_REVISION="<pinned-commit-sha>"
VLLM_VERSION="v0.6.4"   # pin — multi-LoRA behavior varies across minor versions

python -m vllm.entrypoints.openai.api_server \
  --model "${BASE_MODEL}" \
  --revision "${BASE_REVISION}" \
  --dtype bfloat16 \
  --enable-lora \
  --max-loras 8 \
  --max-lora-rank 32 \
  --max-cpu-loras 32 \
  --lora-modules \
      support-tier-1=/mnt/adapters/support-tier-1/2026.11.03-r1 \
      sql-coder=/mnt/adapters/sql-coder/2026.10.21-r3 \
      safety-filter=/mnt/adapters/safety-filter/2026.11.18-r2 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --port 8000
```

Flag semantics (from the vLLM LoRA documentation):

| Flag | Meaning | Common mistake |
|---|---|---|
| `--enable-lora` | Turns on the LoRA code path. | Forgetting it; the engine serves only the base model and silently ignores `model=` adapter names. |
| `--max-loras` | Max adapters resident in HBM simultaneously. | Setting it too low; adapters thrash CPU↔GPU every scheduler step. |
| `--max-lora-rank` | Upper bound on rank across registered adapters. | Setting it to the rank of the smallest adapter; rank-32 adapter rejects at register-time. |
| `--max-cpu-loras` | Max adapters paged on the host side. | Leaving the default when you intend to serve dozens of adapters. |
| `--lora-modules` | Initial registration of named adapters. | Using the raw filesystem path as the exposed name — the alias is what clients send in `model=`. |

#### Kubernetes manifest sketch

```yaml
# deploy.yaml excerpt
containers:
  - name: vllm
    image: vllm/vllm-openai:v0.6.4
    args: ["--model", "meta-llama/Meta-Llama-3-8B-Instruct",
           "--revision", "<pinned-commit-sha>",
           "--enable-lora",
           "--max-loras", "8",
           "--max-lora-rank", "32",
           "--max-cpu-loras", "32",
           "--lora-modules",
             "support-tier-1=/mnt/adapters/support-tier-1/2026.11.03-r1",
             "sql-coder=/mnt/adapters/sql-coder/2026.10.21-r3",
             "safety-filter=/mnt/adapters/safety-filter/2026.11.18-r2"]
    resources:
      limits:
        nvidia.com/gpu: 1
    volumeMounts:
      - name: adapters
        mountPath: /mnt/adapters
        readOnly: true
    readinessProbe:
      httpGet:
        path: /v1/models
        port: 8000
      periodSeconds: 5
```

### 2.3 Request-path contract (artefact C)

Clients address an adapter via the OpenAI-compatible `model` field. The
server must enforce three invariants at admission:

1. **Named adapter must exist.** `model: "sql-coder"` resolves against the
   adapter registry; unknown names return `404 model_not_found`.
2. **Base-model pin must match.** An adapter whose `base_pin` doesn't match
   the running base-model revision is refused at registration time; this
   never surfaces to clients.
3. **Rank must fit.** An adapter whose rank exceeds `--max-lora-rank` is
   refused at registration, returning `400 lora_rank_exceeded` to the
   control-plane caller that attempted to register it.

Example request:

```http
POST /v1/chat/completions
Content-Type: application/json
Authorization: Bearer <token>

{
  "model": "sql-coder",
  "messages": [{"role": "user", "content": "SELECT the top 5 regions by..."}],
  "temperature": 0.1,
  "max_tokens": 256
}
```

Response headers should echo the adapter and base revision so clients can
verify they got what they asked for:

```
X-Served-Base: meta-llama/Meta-Llama-3-8B-Instruct@<pinned-commit-sha>
X-Served-Adapter: sql-coder@2026.10.21-r3
```

### 2.4 Dynamic load / unload path (artefact D)

Static registration via `--lora-modules` is not enough for a real fleet —
adapters arrive and retire on a different cadence from the engine. vLLM
exposes `POST /v1/load_lora_adapter` and `POST /v1/unload_lora_adapter`
when the dynamic-LoRA path is enabled.

Enable it by passing the appropriate environment variable or flag per the
vLLM docs for the pinned version, then:

```bash
# Register a new adapter at runtime
curl -sS -X POST http://engine:8000/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "support-tier-2",
       "lora_path": "/mnt/adapters/support-tier-2/2026.11.25-r1"}'

# Confirm it shows up
curl -sS http://engine:8000/v1/models | jq '.data[].id'

# Retire an adapter
curl -sS -X POST http://engine:8000/v1/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "support-tier-2"}'
```

The load path must:

- Verify the adapter's SHA-256 against `adapters.yaml` before registering.
- Refuse registration if `base_pin` doesn't match the running base.
- Emit an audit log line with caller identity, adapter version, and the
  verified SHA.

Retirement (unload) must be **drain-first, remove-second**: stop admitting
new requests for the adapter, wait for in-flight requests on that adapter
to complete, then unregister. Dropping an adapter while requests are
in-flight on it returns stale tensors to the client.

### 2.5 Mixed-batch demonstration (artefact E)

The behavioural claim of S-LoRA is that **different adapters can share a
decode step**. Prove it:

```python
# mixed_batch_probe.py
import asyncio, httpx, time

PROMPTS = [
    ("support-tier-1", "A customer says their order hasn't arrived..."),
    ("sql-coder",     "Write a query that returns the top 5 regions..."),
    ("safety-filter", "Classify the following message for policy..."),
    ("support-tier-1", "Draft a short apology for a billing error..."),
    ("sql-coder",     "Join orders to customers filtered on country..."),
]

async def one(client, adapter, prompt):
    t0 = time.perf_counter()
    r = await client.post(
        "http://engine:8000/v1/chat/completions",
        json={"model": adapter,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 128, "temperature": 0.0},
        timeout=60,
    )
    r.raise_for_status()
    dt = time.perf_counter() - t0
    return adapter, dt, r.headers.get("X-Served-Adapter")

async def main():
    async with httpx.AsyncClient() as client:
        tasks = [one(client, a, p) for a, p in PROMPTS]
        results = await asyncio.gather(*tasks)
    for adapter, dt, served in results:
        print(f"{adapter:16s}  dt={dt:.2f}s  X-Served-Adapter={served}")

asyncio.run(main())
```

What to look for in the trace:

- The vLLM access log shows requests with distinct `lora` labels batched
  into the same scheduler step (vLLM exposes this in its request log /
  Prometheus metrics; verify against the version's metrics exporter).
- Per-adapter latency does **not** scale linearly with the number of
  concurrent adapters. If it does, `--max-loras` is undersized and
  adapters are thrashing.
- No request to `support-tier-1` is served by a step where only
  `sql-coder` is HBM-resident — the engine must have paged
  `support-tier-1` in before admitting the request.

Capture a 2-minute steady-state trace and keep it. The mod-110 observability
exercise consumes this baseline.

## 3. Validation steps

A reviewer validates in this order.

1. **Catalogue signed and pinned.** `adapters.yaml` lists all adapters with
   `version`, `sha256`, `base_pin`, `rank`, and `owner`. Every `base_pin`
   matches the serving engine's `--revision`.
2. **Engine starts clean.** `python -m vllm.entrypoints.openai.api_server …`
   boots without errors; `GET /v1/models` returns the base model plus every
   adapter in `--lora-modules`.
3. **Unknown adapter rejected.** `POST /v1/chat/completions` with an
   unknown `model` returns a 404, not a silent fallback to the base model.
4. **Rank enforcement.** Attempting to register an adapter whose rank
   exceeds `--max-lora-rank` returns 400 and the engine keeps serving.
5. **Dynamic load / unload path works.** A new adapter can be added and
   removed at runtime without restarting the engine; `X-Served-Adapter`
   on responses tracks the registration state.
6. **Mixed-batch behaviour observed.** The mixed-batch probe (§2.5) shows
   multiple adapters served concurrently; the engine's Prometheus metrics
   confirm per-adapter token counts.
7. **SHA verification on load.** Corrupting one byte of an adapter file
   causes the load path to reject the adapter with an integrity error.
8. **Audit log is complete.** Every load / unload event has caller
   identity, adapter name, version, and verified SHA.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 10 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Catalogue pins base model, adapter versions, ranks, SHA-256s, and owners | 2 |
| 2 | vLLM launch pins engine version, base revision, `--max-loras`, `--max-lora-rank`, `--max-cpu-loras` | 2 |
| 3 | Unknown adapter returns 404; mis-ranked adapter rejected at registration | 2 |
| 4 | Dynamic load / unload path demonstrated with audit logging | 2 |
| 5 | Mixed-batch probe shows ≥ 3 adapters served concurrently in one engine | 2 |
| 6 | Base-model pin mismatch between adapter and engine is refused, not served | 2 |
| 7 | SHA verification rejects a tampered adapter; event is audited | 2 |
| 8 | Steady-state baseline trace captured for downstream observability modules | 2 |

## 5. Common mistakes

- **Mixing LoRA ranks under one `--max-lora-rank`.** Setting
  `--max-lora-rank 16` and then trying to register a rank-32 adapter is
  rejected with a confusing error. Audit the catalogue's `rank` field and
  set the flag to the catalogue maximum.
- **Serving the base model when the adapter is unknown.** Some clients
  send `model: "<old-adapter-name>"` after it is retired; the engine must
  return 404, not quietly serve the base. A silent fallback leaks
  base-model behaviour to callers expecting a fine-tuned response.
- **Co-mingling adapter files across base revisions.** An adapter trained
  against base `revA` loaded into an engine running base `revB` produces
  wrong-looking but syntactically valid output. Always pin `base_pin` in
  the catalogue and refuse registration on mismatch.
- **Forgetting `--max-cpu-loras`.** Default values are small. With dozens
  of adapters, the engine evicts adapters back to object store and reloads
  on every request. Set `--max-cpu-loras` to the realistic catalogue size.
- **Treating adapters as not-a-supply-chain-surface.** An adapter file is a
  model artefact; it can carry tampered weights, poisoned instruction
  responses, or exfiltration triggers. Sign and verify. OWASP ML Top 10
  (ML05 model tampering) and MITRE ATLAS supply-chain techniques both apply.
- **Hot-removing an adapter with in-flight requests.** Clients receive
  truncated or junk tokens. Drain the adapter — stop admitting new work
  for it, wait for in-flight work to complete, then unregister.
- **Not pinning the engine version.** vLLM's multi-LoRA code path has
  changed across minor versions — flag names, defaults, and which LoRA
  kernels are enabled are version-sensitive. Pin the engine image tag and
  verify the flag matrix (`--enable-lora`, `--max-loras`,
  `--max-lora-rank`, `--max-cpu-loras`) against the pinned release's
  documentation. Upgrades are a change-controlled event, not a side-effect
  of `:latest`.
- **Treating `/v1/models` as the catalogue.** The engine's response reflects
  **runtime state**, not the authoritative catalogue. Use `adapters.yaml`
  as the source of truth; reconcile the engine against it on boot.

## 6. References

- Sheng, Y. et al. (2023). *S-LoRA: Serving Thousands of Concurrent LoRA
  Adapters.* https://arxiv.org/abs/2311.03285 — original paper describing
  unified paging, heterogeneous batching, and the `MBGMM`/`MBGMV` kernels
  this exercise relies on.
- Hu, E. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language
  Models.* https://arxiv.org/abs/2106.09685 — the underlying adapter
  format and its rank / alpha semantics.
- vLLM. *Using LoRA Adapters.*
  https://docs.vllm.ai/en/latest/models/lora.html — official documentation
  for the flags, request path, and dynamic load / unload endpoints used in
  §2.2–§2.4. Verify flag names against the pinned engine version before
  copying.
- Hugging Face PEFT. *LoRA Configuration.*
  https://huggingface.co/docs/peft — reference for the LoRA file layout
  (`adapter_config.json`, `adapter_model.safetensors`) that the catalogue
  points at.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — **ML05 (Model Tampering)** is the direct hit: an adapter is a model
  artefact and tampering is detected by the SHA check in §2.1. ML03
  (Training Data Tampering) applies at training time upstream of this
  exercise but motivates the catalogue signature.
- [mitre-atlas](https://atlas.mitre.org/) — `AML.T0010 ML Supply Chain
  Compromise` is the explicit threat that adapter-file signing addresses.
  `AML.T0043 Craft Adversarial Data` motivates the request-path contract
  (§2.3) refusing unknown adapters rather than silently falling back.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  the **Map** and **Measure** functions require an inventory of trained
  artefacts with provenance. `adapters.yaml` is that inventory for the
  adapter tier.
