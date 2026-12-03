# Solution — Exercise 03: Cost-Aware Router Authoring with LiteLLM Shape

> Paired learning file: [`lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-03-cost-aware-router-authoring-with-litellm-shape.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-03-cost-aware-router-authoring-with-litellm-shape.md)
> Module: `mod-106-multi-model-and-adapter-serving`
> Type: implementation / configuration

## 1. Solution overview

The learner authors a **cost-aware router config** in the shape LiteLLM
exposes — `model_list` of upstream deployments, per-deployment cost and
rate-limit metadata, and a `router_settings` block with a routing strategy
that chooses between them on each request. The router shape is useful on
its own; LiteLLM is the open proxy that happens to codify it. The lesson
underneath — route by **cost, capacity, and capability**, not model name —
applies regardless of which proxy ships.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Upstream inventory | YAML table | Each upstream is listed with its cost per 1k input / output tokens, context window, and capability tags |
| B — Router config | `config.yaml` | `model_list`, `router_settings`, and a `model_group_alias` block that exposes logical names to clients |
| C — Routing policy document | Markdown | Rules for how a request is classified and dispatched; fallbacks on error / rate-limit documented |
| D — Cost accounting hook | Code + schema | Each response is logged with `model_name`, `tokens_in`, `tokens_out`, derived `cost_usd`, `tenant_id` |
| E — Smoke test | Script + results | Three class-of-request shapes dispatch to the expected upstream; fallback triggers on an induced 429 |

### What "cost-aware" actually means here

Three dimensions of cost move with every routing decision:

1. **Direct inference cost.** Hosted APIs bill per token in / out; self-
   hosted engines bill per GPU-hour amortised over served tokens. Cost per
   1k tokens is not a constant — it depends on the upstream's price list,
   the model's output-token distribution, and the serving engine's
   utilisation.
2. **Latency cost.** p99 latency affects user experience; TTFT affects
   streaming UX. A cheaper upstream that is 2× slower is often the
   expensive choice when SLO breaches cost on-call hours, SLO credits, or
   downstream retries.
3. **Capability cost.** Routing a complex structured-output request to a
   smaller / cheaper model that fails format compliance costs a retry,
   not a saving. Capability must be a filter before cost is a sort.

The router's job is to enforce the order: **capability filter → capacity
gate → cost sort**, with fallbacks on failure. Reversing the order
(cheap-first) is the classic mistake.

## 2. Worked answer — implementation

### 2.1 Upstream inventory (artefact A)

The raw inputs the router needs about each upstream. Keep this as a
separate document reviewed by finance **and** the serving team:

| Upstream | Role | Context | Input / Output capabilities | Approx. $ / 1k input | Approx. $ / 1k output | Notes |
|---|---|---|---|---|---|---|
| `openai-gpt-4o` | Frontier, hosted | 128 k | text + image | see vendor price page | see vendor price page | Rate limit by org |
| `anthropic-sonnet` | Frontier, hosted | 200 k | text + image | see vendor price page | see vendor price page | Rate limit by org |
| `vllm-llama3-8b` | Self-hosted, general | 8 k | text | GPU-hour amortised | GPU-hour amortised | Fleet from mod-109 |
| `vllm-llama3-70b` | Self-hosted, premium | 8 k | text | GPU-hour amortised | GPU-hour amortised | Tensor-parallel, see mod-107 |
| `vllm-embed-small` | Self-hosted, embeddings | 2 k | text → vector | Sub-cent per 1k | n/a | Batch-tolerant |

Where the exercise asks for live prices, keep the number out of this
document and reference the provider's pricing page from `config.yaml`.
Prices change and a stale number baked into training material becomes a
budget bug.

### 2.2 Router config (artefact B)

The LiteLLM proxy config shape (versioned; verify against the pinned
LiteLLM release):

```yaml
# config.yaml
model_list:
  # --- Frontier, hosted ---
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
      rpm: 5000
      tpm: 1200000
    model_info:
      mode: chat
      supports_vision: true
      max_tokens: 128000
      input_cost_per_token:  0.0        # pulled from provider page; keep at 0 until syncing
      output_cost_per_token: 0.0

  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-sonnet-<pinned-version>
      api_key: os.environ/ANTHROPIC_API_KEY
      rpm: 4000
      tpm: 400000
    model_info:
      mode: chat
      supports_vision: true
      max_tokens: 200000

  # --- Self-hosted, OpenAI-compatible ---
  - model_name: llama3-8b
    litellm_params:
      model: openai/meta-llama/Meta-Llama-3-8B-Instruct
      api_base: http://vllm-8b.internal:8000/v1
      api_key: os.environ/VLLM_INTERNAL_TOKEN
      rpm: 1000
      tpm: 300000
    model_info:
      mode: chat
      max_tokens: 8192

  - model_name: llama3-70b
    litellm_params:
      model: openai/meta-llama/Meta-Llama-3-70B-Instruct
      api_base: http://vllm-70b.internal:8000/v1
      api_key: os.environ/VLLM_INTERNAL_TOKEN
      rpm: 300
      tpm: 100000
    model_info:
      mode: chat
      max_tokens: 8192

  - model_name: embed-small
    litellm_params:
      model: openai/BAAI/bge-small-en
      api_base: http://vllm-embed.internal:8000/v1
      api_key: os.environ/VLLM_INTERNAL_TOKEN
    model_info:
      mode: embedding

# Logical model groups exposed to clients.
# A client asks for "default-chat" and the router picks an underlying
# deployment based on router_settings.
router_settings:
  routing_strategy: usage-based-routing-v2   # or latency-based-routing / simple-shuffle
  model_group_alias:
    default-chat:
      - llama3-8b
      - gpt-4o          # fallback when 8b lacks capability
    structured-output:
      - gpt-4o
      - claude-sonnet
    long-context:
      - claude-sonnet
      - gpt-4o
    embeddings:
      - embed-small

  num_retries: 2
  retry_after: 5
  fallbacks:
    - llama3-8b: [gpt-4o]
    - llama3-70b: [claude-sonnet, gpt-4o]
  context_window_fallbacks:
    - llama3-8b: [claude-sonnet]        # kick to long-context when input exceeds 8k
  cooldown_time: 60                      # back off a failing deployment

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  database_url: os.environ/LITELLM_DB_URL
  alerting: ["slack", "pagerduty"]
  alerting_threshold: 300                # seconds to acknowledge
```

Verify the exact keys against the pinned LiteLLM version — the config
schema has evolved and names like `routing_strategy`, `cooldown_time`, and
`context_window_fallbacks` have shifted across releases. Check the
`litellm` project release notes for the pinned version before copying
this config into production.

### 2.3 Routing policy document (artefact C)

The router's decision logic, written so a reviewer can trace any request:

```
1. Classify the request:
   a. If "input.images" is non-empty         → class = vision
   b. If estimated_input_tokens > 8000       → class = long-context
   c. If response_format == "json_object" OR
      system prompt declares "STRUCTURED"    → class = structured
   d. If endpoint is /embeddings             → class = embedding
   e. Otherwise                              → class = default

2. Map class → model group alias:
   vision       → structured-output
   long-context → long-context
   structured   → structured-output
   embedding    → embeddings
   default      → default-chat

3. Within the alias, pick deployment:
   - Filter out deployments with context_window < estimated_input_tokens.
   - Filter out deployments currently in cooldown.
   - Apply routing_strategy (usage-based-routing-v2 by default) which
     balances on headroom under RPM / TPM; break ties by lowest cost.

4. Execute. On error:
   - 429 / rate-limit            → mark deployment cooling for cooldown_time,
                                    retry via fallbacks list.
   - Context overflow            → use context_window_fallbacks.
   - Timeout > deadline          → fail the request (do NOT retry a long call).
   - Hard upstream 5xx           → one retry, then fail.

5. Record the chosen deployment in the response header
   `X-Router-Deployment`, and in the accounting log (§2.4).
```

The classifier is a local function, not an LLM call — using an LLM to pick
an LLM adds latency and money for no gain.

### 2.4 Cost accounting hook (artefact D)

Every response the router returns must produce an accounting row. Schema:

```sql
CREATE TABLE router_usage (
  request_id       TEXT PRIMARY KEY,
  received_at      TIMESTAMPTZ NOT NULL,
  tenant_id        TEXT NOT NULL,
  client_model     TEXT NOT NULL,        -- e.g. "default-chat"
  resolved_model   TEXT NOT NULL,        -- e.g. "llama3-8b"
  class            TEXT NOT NULL,        -- vision / long-context / …
  tokens_in        INTEGER NOT NULL,
  tokens_out       INTEGER NOT NULL,
  cost_usd         NUMERIC(10, 6) NOT NULL,
  ttft_ms          INTEGER,
  e2e_ms           INTEGER,
  status           TEXT NOT NULL,        -- success / fallback / failure
  error_code       TEXT
);
```

LiteLLM has a callbacks mechanism; wire the hook through there so it fires
exactly once per terminal response (not once per internal retry):

```python
# callbacks.py
from litellm.integrations.custom_logger import CustomLogger
import os, json, time

class UsageLogger(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        tokens_in  = response_obj["usage"]["prompt_tokens"]
        tokens_out = response_obj["usage"]["completion_tokens"]
        cost = kwargs.get("response_cost") or 0.0  # LiteLLM pricing plugin
        row = {
            "request_id":     kwargs["litellm_call_id"],
            "received_at":    start_time.isoformat(),
            "tenant_id":      kwargs["metadata"].get("tenant_id", "unknown"),
            "client_model":   kwargs.get("model_alias") or kwargs["model"],
            "resolved_model": kwargs["model"],
            "class":          kwargs["metadata"].get("class", "default"),
            "tokens_in":      tokens_in,
            "tokens_out":     tokens_out,
            "cost_usd":       cost,
            "e2e_ms":         int((end_time - start_time).total_seconds() * 1000),
            "status":         "success",
        }
        await _db.execute(INSERT_SQL, row)   # replace with your writer

    async def async_log_failure_event(self, kwargs, exc, start_time, end_time):
        ...  # write a status="failure" row with error_code
```

Register it in `config.yaml`:

```yaml
litellm_settings:
  callbacks: ["usage_logger.UsageLogger"]
```

Billing invariant: for a given calendar day, `sum(cost_usd) grouped by
tenant_id` must equal the number the provider bills for that tenant's
traffic, within the pricing plugin's declared drift. Reconciling monthly
is how you catch router mis-attribution bugs.

### 2.5 Smoke test (artefact E)

Three canonical shapes exercise the policy from §2.3. Run before and after
every config change:

```python
# router_smoke.py
import httpx, json

ROUTER = "http://router:4000/v1"
HEADERS = {"Authorization": "Bearer " + MASTER_KEY,
           "x-tenant-id": "smoke"}

def post(path, body, extra_headers=None):
    hdrs = dict(HEADERS); hdrs.update(extra_headers or {})
    r = httpx.post(f"{ROUTER}{path}", json=body, headers=hdrs, timeout=30)
    r.raise_for_status()
    return r

# 1. Default chat → should land on llama3-8b under normal conditions.
r = post("/chat/completions", {
    "model": "default-chat",
    "messages": [{"role": "user", "content": "Summarise the Phoenicians in 50 words."}],
    "max_tokens": 80,
})
assert r.headers["X-Router-Deployment"] == "llama3-8b"

# 2. Structured output → should land on gpt-4o (per alias order).
r = post("/chat/completions", {
    "model": "structured-output",
    "messages": [{"role": "system", "content": "STRUCTURED"},
                 {"role": "user",   "content": "Extract a {name, email} JSON from: ..."}],
    "response_format": {"type": "json_object"},
    "max_tokens": 200,
})
assert r.headers["X-Router-Deployment"] == "gpt-4o"

# 3. Long-context → should NOT land on llama3-8b even if listed first.
payload = {"model": "default-chat",
           "messages": [{"role": "user", "content": LONG_INPUT_12K_TOKENS}],
           "max_tokens": 200}
r = post("/chat/completions", payload)
assert r.headers["X-Router-Deployment"] != "llama3-8b"

# 4. Induced 429 on llama3-8b → router must fall back to gpt-4o and still succeed.
# Use the router's admin API or the provider's sandbox to force a 429 for llama3-8b,
# then re-run request #1 and assert X-Router-Deployment == "gpt-4o" and status == 200.
```

Attach the output. If any assertion fails, the router config lies about
what it will do.

## 3. Validation steps

1. **Upstream inventory complete.** Every upstream has context, capability
   tags, and a documented price source (even if the number is empty).
2. **Config schema valid.** `litellm --config config.yaml --test` (or the
   equivalent for the pinned version) exits clean; no deprecated keys.
3. **Aliases map to multiple deployments.** No alias has a single
   deployment with no fallback. A single-path alias is a single point of
   failure.
4. **Routing policy document covers every class in the classifier.** A
   class with no documented target is a configuration bug.
5. **Accounting hook fires.** Every successful request produces a row in
   `router_usage` with non-zero `tokens_in` and `tokens_out`.
6. **Smoke test passes.** All four assertions in §2.5 hold.
7. **Reconciliation.** A spot check of one day's `sum(cost_usd)` for one
   tenant matches the provider-reported number within declared drift.
8. **Secrets not in `config.yaml`.** `OPENAI_API_KEY` etc. are resolved
   from environment / secret store, not hardcoded.

## 4. Rubric / review checklist

Score each item 0 / 1 / 2. Passing: ≥ 10 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Upstream inventory names context, capabilities, and a price source | 2 |
| 2 | `model_list` pins each upstream's model string, rate limits, and max_tokens | 2 |
| 3 | `model_group_alias` exposes logical names; every alias has a fallback | 2 |
| 4 | Routing policy: capability filter runs before cost sort | 2 |
| 5 | Context-window fallback is explicit and tested | 2 |
| 6 | Accounting hook writes `tenant_id`, `resolved_model`, `tokens_in/out`, `cost_usd` | 2 |
| 7 | Smoke test covers default, structured, long-context, and 429 fallback paths | 2 |
| 8 | No secret material lives in `config.yaml`; it is resolved via env / secret store | 2 |

## 5. Common mistakes

- **Cheap-first routing.** Sorting candidates by `$ / 1k tokens` before
  filtering on capability lands structured-output requests on a model
  that can't produce valid JSON. Each retry costs the "saved" money
  twice. Capability → capacity → cost.
- **Hardcoding list prices.** Pricing moves. A number compiled into
  `config.yaml` at write time becomes a quiet budget bug. Use the pricing
  plugin that LiteLLM ships with for the pinned version; verify monthly.
- **Single-deployment aliases.** An alias with one upstream is a single
  point of failure disguised as a router. Every alias listed to clients
  must have at least one fallback.
- **Retrying long requests.** A 90-second completion that timed out is
  **already paid for** at the upstream and will re-run the whole prompt
  on retry. Never retry a request whose latency puts it above the
  streaming SLO; return the timeout and let the client retry with
  deliberation.
- **Logging secrets.** The `kwargs` object in the callback includes the
  raw request. Strip `api_key` / `Authorization` / `messages[*].content`
  if content is sensitive, before writing to the usage table.
- **No cooldown.** Without `cooldown_time`, a failing upstream is picked
  again on the next request, fails again, and the pattern pathological-
  cascades. Cooldown is 60 s minimum.
- **Mixing embedding and chat in one alias.** They have different request
  shapes. The classifier must separate them before the router sees them.
- **Treating the router as authoritative for tenant identity.** The
  `tenant_id` must come from a verified caller identity (OIDC, mTLS,
  signed JWT), not an unverified header. Otherwise the cost accounting
  is wrong and cross-tenant attribution is spoofable.

## 6. References

- LiteLLM. *LiteLLM Proxy Overview.*
  https://docs.litellm.ai/docs/proxy/overview — reference for
  `model_list`, `router_settings`, `fallbacks`, and `model_group_alias`
  used throughout §2.2. Verify keys against the pinned release.
- LiteLLM. *Routing Strategies.*
  https://docs.litellm.ai/docs/routing — definitions of `simple-shuffle`,
  `usage-based-routing-v2`, `latency-based-routing`, and when each is
  appropriate.
- LiteLLM. *Custom Callbacks.*
  https://docs.litellm.ai/docs/observability/custom_callback — the
  hook contract that §2.4 extends for usage accounting.
- OpenAI. *API Reference.* https://platform.openai.com/docs/api-reference
  — upstream shape that both the hosted and self-hosted endpoints emulate.
- Anthropic. *Messages API.* https://docs.anthropic.com/en/api/messages
  — upstream shape for the `anthropic/*` deployments.
- vLLM. *OpenAI-Compatible Server.*
  https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html —
  the API surface the self-hosted deployments expose to the router.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — the router sits on the authentication boundary; the tenant-identity
  warning in common mistakes maps to the input-manipulation / supply-chain
  families here.
- [mitre-atlas](https://atlas.mitre.org/) — `AML.T0034 Resource
  Exhaustion` directly motivates per-deployment RPM / TPM caps and
  cooldown; `AML.T0043 Craft Adversarial Data` motivates declaring
  capabilities and refusing to downgrade to models that can't satisfy
  them.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  the **Measure** function requires tracked cost / performance per model
  per tenant; the `router_usage` table is a direct implementation of
  that measurement capability.
