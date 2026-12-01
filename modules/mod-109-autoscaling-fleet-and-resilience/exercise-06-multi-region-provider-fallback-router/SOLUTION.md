# Solution — Exercise 06: Multi-Region Provider-Fallback Router

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-06-multi-region-provider-fallback-router.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-06-multi-region-provider-fallback-router.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: design + implementation / routing

## 1. Solution overview

Even with the resilience work from
[[exercise-05-spot-preemption-drain-and-failover]], one region's GPU fleet
can degrade for reasons out of the serving team's control: a spot-capacity
regional reclaim, an upstream dependency outage, a bad model rollout, a
network partition, or a cloud-provider incident. The learner designs a
router that fronts the inference endpoint with a **multi-region +
multi-provider** fallback plan:

1. **Primary**: a self-hosted region (e.g. `us-east1`).
2. **Secondary**: a second self-hosted region (e.g. `us-west2`).
3. **Fallback**: an external managed-model provider (OpenAI, Anthropic,
   Google, Bedrock, Azure OpenAI) that can answer the same request with
   an equivalent model.

Each tier has its own cost, latency, and semantic-equivalence profile;
the router chooses per request based on a health signal and a routing
policy, and records enough telemetry to decide whether a prolonged
fallback is a *degradation* or a *sustained operating mode*.

The four artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Routing policy | Markdown + table | Primary / secondary / fallback defined; health signal and tier-selection rule specified; semantic-equivalence contract per tier |
| B — Reference router | Code (Python or Go) | Receives one OpenAI-compatible request, selects a tier, runs with circuit breaker + timeout, falls back on breach, emits structured telemetry |
| C — Deployment manifests | YAML | Router Deployment + Service + Ingress; health-check endpoints; one instance per primary region |
| D — Failover drill | Script + log | Kill the primary endpoint → requests complete via secondary; kill secondary → requests complete via external provider; dashboard shows tier distribution |

The exercise is **not** a reimplementation of Envoy / AWS Global
Accelerator / NGINX Plus. It is a thin application-layer router that
understands the inference-specific contract — request bodies, tokenizer
compatibility, provider SDK quirks, cost — and makes the policy decisions
that a generic L7 proxy cannot.

### Why the router is application-layer, not DNS or BGP

- **DNS failover** (health-checked `A` records, Route 53 / Cloud DNS) is
  too coarse-grained. TTL caching means clients see the old record for
  minutes after the primary dies. For inference workloads where the SLO
  budget is seconds, DNS is a backstop, not a first response.
- **Anycast / BGP** steers connections at the network layer. Good for
  latency, blind to request-level signals (which model, which tenant,
  which SLO class), and with no way to swap *provider* semantics.
- **Generic L7 proxy** (Envoy, HAProxy, NGINX) can do active-passive
  routing with health checks, but cannot:
  - Translate request bodies between OpenAI-schema and a different
    provider's schema.
  - Enforce per-tier cost budgets.
  - Make per-request semantic-equivalence decisions (short prompts to
    cheap fallback, long prompts to self-hosted only).
- An **application-layer router** inherits all the L7 proxy concerns
  (timeouts, retries, circuit breaking) and layers on the inference-
  specific logic above them.

The router does not replace the L7 proxy; it sits in front of per-region
inference services and behind the client-facing ingress.

### The three tiers, concretely

| Tier | Example | Latency envelope | Cost | Semantic equivalence |
|---|---|---|---|---|
| **Primary — self-hosted, home region** | vLLM in `us-east1` | Target SLO; fully under control | ~GPU hourly ÷ served tokens | Exact (same model, same weights, same tokenizer, same sampler) |
| **Secondary — self-hosted, peer region** | vLLM in `us-west2` | Target SLO + inter-region RTT | Same as primary + egress | Exact |
| **Fallback — external provider** | Anthropic `claude-3-5-haiku`, OpenAI `gpt-4o-mini`, Bedrock, Azure OpenAI | Provider SLO; typically slower first-token than warm self-host | Per-token billed by provider | **Approximate** — different weights, different tokenizer, different safety behavior; see §5 |

Pin the exact model IDs and API versions of the external fallbacks in
the routing policy. Provider-model IDs change on short notice; a
fallback that silently rolls from `gpt-4o-mini-2024-07-18` to
`gpt-4o-mini-latest` is a correctness regression the router must own.

## 2. Implementation — worked design

### 2.1 Routing policy (artefact A)

A table that the router reads as configuration. One row per tier. Example:

```yaml
# routing-policy.yaml
tiers:
  - name: primary
    provider: vllm
    endpoint: http://vllm.us-east1.svc.cluster.local:8000/v1/completions
    model: meta-llama/Meta-Llama-3.1-8B-Instruct
    timeout_ms: 2000              # one-request deadline for prefill + decode
    first_token_timeout_ms: 1200  # TTFT budget; separate because we can retry mid-stream
    max_in_flight: 500
    cost_per_mtok_usd: 0.4        # internal accounting

  - name: secondary
    provider: vllm
    endpoint: http://vllm.us-west2.svc.cluster.local:8000/v1/completions
    model: meta-llama/Meta-Llama-3.1-8B-Instruct
    timeout_ms: 2500              # includes inter-region RTT
    first_token_timeout_ms: 1800
    max_in_flight: 500
    cost_per_mtok_usd: 0.5        # higher: egress + under-utilized peer region

  - name: fallback
    provider: anthropic
    endpoint: https://api.anthropic.com/v1/messages
    model: claude-3-5-haiku-20241022
    api_version: "2023-06-01"
    timeout_ms: 4000
    first_token_timeout_ms: 3000
    max_in_flight: 50             # respect provider rate limits
    cost_per_mtok_usd: 1.0        # illustrative; verify against provider pricing docs
    disallowed_request_classes:
      - fine_tune_grounded         # do not send prompts that reference
                                    # our internal fine-tune's behavior
      - long_context_above_32k     # provider model's context differs

policy:
  selection:
    - condition: breaker[primary] == open
      prefer: secondary
    - condition: breaker[primary] == open && breaker[secondary] == open
      prefer: fallback
    - condition: request.class in disallowed_request_classes[fallback]
      exclude: [fallback]
    - condition: request.class == internal_only
      allow_only: [primary, secondary]
    - default: primary

  circuit_breaker:
    error_threshold_pct: 50
    window_seconds: 30
    minimum_requests: 20
    open_duration_seconds: 20     # half-open after 20 s
```

The policy encodes three decisions:

- **Which tier to try first.** Default is primary; circuit-breaker state
  shifts the preference.
- **Which tiers are legal for this request.** Semantic equivalence may
  rule the fallback tier out for a given request class.
- **When to break the circuit on a failing tier** so we stop paying
  latency cost on known-bad backends.

### 2.2 Reference router (artefact B)

A ~250-LOC Python router, synchronous for clarity. Production should use
`asyncio` or Go, but the control flow is the same.

```python
# router.py — single-file reference; production uses async
import os, json, time, threading
from dataclasses import dataclass
from typing import Any, Optional
import httpx
import yaml

@dataclass
class Tier:
    name: str
    provider: str
    endpoint: str
    model: str
    timeout_ms: int
    first_token_timeout_ms: int
    cost_per_mtok_usd: float
    disallowed_request_classes: list[str]
    api_version: Optional[str] = None

@dataclass
class BreakerState:
    opened_at: Optional[float] = None
    rolling_errors: int = 0
    rolling_requests: int = 0
    rolling_window_start: float = 0.0
    lock: threading.Lock = None

    def __post_init__(self):
        self.lock = threading.Lock()
        self.rolling_window_start = time.monotonic()

class Router:
    def __init__(self, policy_path: str):
        with open(policy_path) as f:
            cfg = yaml.safe_load(f)
        self.tiers = {t["name"]: Tier(**{k: v for k, v in t.items()
                                         if k != "max_in_flight"})
                      for t in cfg["tiers"]}
        self.policy = cfg["policy"]
        self.breakers = {name: BreakerState() for name in self.tiers}
        self.cb = cfg["policy"]["circuit_breaker"]

    def _breaker_open(self, name: str) -> bool:
        b = self.breakers[name]
        with b.lock:
            if b.opened_at is None:
                return False
            if time.monotonic() - b.opened_at > self.cb["open_duration_seconds"]:
                # half-open: next call tries, result decides
                b.opened_at = None
                b.rolling_errors = 0
                b.rolling_requests = 0
                return False
            return True

    def _record(self, name: str, ok: bool):
        b = self.breakers[name]
        with b.lock:
            now = time.monotonic()
            if now - b.rolling_window_start > self.cb["window_seconds"]:
                b.rolling_errors = 0
                b.rolling_requests = 0
                b.rolling_window_start = now
            b.rolling_requests += 1
            if not ok:
                b.rolling_errors += 1
            if (b.rolling_requests >= self.cb["minimum_requests"] and
                100 * b.rolling_errors / b.rolling_requests >= self.cb["error_threshold_pct"]):
                b.opened_at = now

    def _pick_order(self, req_class: str) -> list[str]:
        order = []
        if not self._breaker_open("primary") and req_class not in \
            self.tiers["primary"].disallowed_request_classes:
            order.append("primary")
        if not self._breaker_open("secondary") and req_class not in \
            self.tiers["secondary"].disallowed_request_classes:
            order.append("secondary")
        if not self._breaker_open("fallback") and req_class not in \
            self.tiers["fallback"].disallowed_request_classes:
            order.append("fallback")
        return order

    def complete(self, request: dict) -> dict:
        req_class = request.get("x_request_class", "generic")
        order = self._pick_order(req_class)
        if not order:
            raise RuntimeError("all tiers unavailable")

        for name in order:
            tier = self.tiers[name]
            t0 = time.perf_counter()
            try:
                body, headers = self._shape_request(tier, request)
                with httpx.Client(timeout=tier.timeout_ms / 1000) as c:
                    r = c.post(tier.endpoint, json=body, headers=headers)
                r.raise_for_status()
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._record(name, True)
                return self._shape_response(tier, r.json(), name, elapsed_ms)
            except (httpx.HTTPError, httpx.TimeoutException) as e:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                self._record(name, False)
                self._log(name, "fail", elapsed_ms, str(e))
                continue

        raise RuntimeError("all tiers tried; none succeeded")

    def _shape_request(self, tier: Tier, request: dict):
        """Translate the OpenAI-schema internal request to tier's schema."""
        if tier.provider == "vllm":
            body = {
                "model": tier.model,
                "prompt": request["prompt"],
                "max_tokens": request.get("max_tokens", 256),
                "temperature": request.get("temperature", 0.0),
            }
            return body, {}
        if tier.provider == "anthropic":
            body = {
                "model": tier.model,
                "max_tokens": request.get("max_tokens", 256),
                "messages": [
                    {"role": "user", "content": request["prompt"]},
                ],
                "temperature": request.get("temperature", 0.0),
            }
            headers = {
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": tier.api_version,
                "content-type": "application/json",
            }
            return body, headers
        raise ValueError(f"unknown provider {tier.provider}")

    def _shape_response(self, tier: Tier, raw: dict,
                        tier_name: str, elapsed_ms: float) -> dict:
        """Translate tier response back into the internal OpenAI schema."""
        if tier.provider == "vllm":
            text = raw["choices"][0]["text"]
        elif tier.provider == "anthropic":
            text = raw["content"][0]["text"]
        else:
            raise ValueError(f"unknown provider {tier.provider}")

        return {
            "text": text,
            "served_by": tier_name,
            "model": tier.model,
            "elapsed_ms": elapsed_ms,
        }

    def _log(self, tier: str, status: str, elapsed_ms: float, err: str = ""):
        print(json.dumps({
            "ts": time.time(), "tier": tier, "status": status,
            "elapsed_ms": elapsed_ms, "err": err,
        }), flush=True)
```

A minimal FastAPI wrapper exposes `POST /v1/completions` and emits
Prometheus metrics `router_tier_requests_total{tier,status}` and
`router_tier_latency_ms_bucket{tier}`.

### 2.3 Deployment manifests (artefact C)

```yaml
# router-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: inference-router
  namespace: edge
spec:
  replicas: 3
  selector:
    matchLabels:
      app: inference-router
  template:
    metadata:
      labels:
        app: inference-router
    spec:
      containers:
        - name: router
          image: inference/router:<pinned>
          ports:
            - containerPort: 8080
          env:
            - name: ANTHROPIC_API_KEY
              valueFrom:
                secretKeyRef:
                  name: provider-keys
                  key: anthropic
          volumeMounts:
            - name: policy
              mountPath: /etc/router
          readinessProbe:
            httpGet: { path: /readyz, port: 8080 }
            periodSeconds: 3
          livenessProbe:
            httpGet: { path: /livez, port: 8080 }
            periodSeconds: 10
      volumes:
        - name: policy
          configMap:
            name: router-policy
```

```yaml
# router-service.yaml
apiVersion: v1
kind: Service
metadata:
  name: inference-router
  namespace: edge
spec:
  selector:
    app: inference-router
  ports:
    - port: 443
      targetPort: 8080
  type: ClusterIP
```

The router runs in both regions — the one closest to the client wins
under anycast or latency-based DNS, and the policy inside each router
knows about both regions. This is **active-active** at the router layer,
and *either* **active-active or active-passive** at the engine layer
(depending on how the learner sets `primary` in each region's copy of
the policy).

### 2.4 Failover drill (artefact D)

```bash
# tier-failover-drill.sh
set -euo pipefail

SVC=https://inference-router.edge.example.com/v1/completions

# Baseline — all tiers up
echo "baseline"
curl -s "$SVC" -d @req.json | jq .served_by
# Expect: "primary"

# Simulate primary failure by forcing the primary endpoint to 503
kubectl -n serve patch deployment vllm-inference \
  --type merge -p '{"spec":{"replicas":0}}'
sleep 5
echo "primary down"
curl -s "$SVC" -d @req.json | jq .served_by
# Expect: "secondary"

# Simulate secondary failure
kubectl --context=us-west2 -n serve patch deployment vllm-inference \
  --type merge -p '{"spec":{"replicas":0}}'
sleep 5
echo "primary + secondary down"
curl -s "$SVC" -d @req.json | jq .served_by
# Expect: "fallback"

# Restore secondary; router should prefer it over fallback within breaker window
kubectl --context=us-west2 -n serve patch deployment vllm-inference \
  --type merge -p '{"spec":{"replicas":3}}'
sleep 30
echo "secondary restored"
curl -s "$SVC" -d @req.json | jq .served_by
# Expect: "secondary" after breaker half-opens

# Restore primary
kubectl -n serve patch deployment vllm-inference \
  --type merge -p '{"spec":{"replicas":3}}'
sleep 30
echo "fully restored"
curl -s "$SVC" -d @req.json | jq .served_by
# Expect: "primary"
```

Grafana dashboard checks:

```promql
sum by (tier) (rate(router_tier_requests_total{status="ok"}[1m]))
sum by (tier) (rate(router_tier_requests_total{status="fail"}[1m]))
histogram_quantile(0.99, sum by (le, tier) (rate(router_tier_latency_ms_bucket[2m])))
```

A passing submission shows the tier labels shifting through
primary → secondary → fallback as the drill progresses, with no gap in
successful completions across the window.

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Routing policy documented.** Three tiers named, with endpoints,
   models, timeouts, and semantic-equivalence contract. External provider
   model IDs and API versions pinned.
2. **Request class controls present.** Policy defines request classes
   that are **not allowed** to fall back externally (internal-only,
   long-context). Router honors this.
3. **Circuit breaker implemented.** Error-rate threshold, window, and
   open-duration encoded in both policy and code. Half-open probing
   transitions back to closed on success.
4. **Translation symmetric.** `_shape_request` and `_shape_response` cover
   every tier the router will touch; integration test proves round-trip
   on each tier.
5. **Telemetry emitted.** Per-tier request count, success rate, and
   latency are visible in Prometheus; dashboard shows tier distribution
   over time.
6. **Deployment proper.** Multiple router replicas per region, readiness
   gated on upstream reachability. Secrets for provider API keys are
   managed via `Secret` (not baked into the image).
7. **Drill produces the right story.** The failover-drill log shows
   tiered degradation and recovery; no requests return 5xx to the client.
8. **Cost accounting.** The router records cost per tier per request and
   a dashboard panel shows cumulative cost by tier; sustained fallback
   use is visibly a cost event, not a silent one.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 12 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Routing policy covers 3 tiers with timeouts, models, API versions pinned | 2 |
| 2 | Semantic-equivalence contract explicit per tier, including request-class exclusions | 2 |
| 3 | Circuit breaker with window / threshold / half-open probe implemented and tested | 2 |
| 4 | Request-body translation symmetric across tiers; integration tests per provider | 2 |
| 5 | Router deployed in multiple regions with health-gated readiness probes | 2 |
| 6 | Failover drill shows ordered tiered degradation and recovery under load | 2 |
| 7 | Telemetry panels show tier distribution, latency per tier, and cost per tier | 2 |
| 8 | Common mistakes in §5 relevant to the lab are addressed explicitly | 2 |

## 5. Common mistakes

- **Treating the external fallback as semantically equivalent.** Different
  weights, different tokenizer, different safety fine-tuning, different
  context window. A fallback that returns a different style, refuses
  prompts the self-hosted model answers, or truncates long contexts is a
  **functional regression** masquerading as "we stayed up". Classify
  request classes that are *not* allowed to fall back externally and
  honor the classification.
- **Fallback leaks internal data to a third party.** Prompts that
  reference proprietary context (internal docs, fine-tuned behavior,
  tenant-isolated data) must not be routed to an external provider.
  Encode this as a request-class exclusion; audit it.
- **No cost accounting on fallback.** External-provider tokens can be
  10–100× the amortized cost of self-hosted. A silent, extended fallback
  is a budget event with no owner. Tag cost per tier; alert on sustained
  tier=fallback traffic.
- **Timeout per request, not per phase.** TTFT and total latency need
  separate budgets. A 4 s total-request timeout gives the user no first
  token for 4 s if the provider is slow; prefer a `first_token_timeout`
  that triggers mid-stream failover.
- **Retries without idempotency.** POST `/completions` is effectively
  idempotent for stateless prompting but **not** for tool-use flows that
  mutate external state. Retries on write-effect requests must be
  gated on an idempotency key.
- **Circuit breaker that never half-opens.** A primary-down state that
  the router never retries leaves the fleet on secondary / fallback
  forever. Half-open probing with capped frequency is the fix.
- **Model-ID string is a `latest` alias.** External providers rotate the
  model behind `latest`; the fallback silently switches behavior. Pin
  the dated model ID; monitor the provider's deprecation schedule.
- **Router running in only one region.** A single-region router in front
  of a multi-region fleet is the new single point of failure. Run the
  router in every region, behind a geo / health-aware DNS or anycast
  front-end.
- **No "all tiers down" plan.** The router raises `RuntimeError` when
  every tier is open-circuit. That must become a structured 503 with
  `Retry-After` at the client, and the gateway should serve a bounded,
  cached last-known-good response when safe to do so.

## 6. References

- Google SRE. *Handling Overload.*
  https://sre.google/sre-book/handling-overload/ — reference for circuit
  breaker and graceful-degradation patterns borrowed here.
- Netflix Tech Blog. *Hystrix (archived).* 
  https://github.com/Netflix/Hystrix/wiki — the canonical write-up of
  circuit-breaker + bulkhead + fallback semantics used in §2.2.
- Microsoft. *Retry pattern.*
  https://learn.microsoft.com/azure/architecture/patterns/retry — reference
  for structured retry with backoff and idempotency considerations.
- Microsoft. *Circuit breaker pattern.*
  https://learn.microsoft.com/azure/architecture/patterns/circuit-breaker
  — reference used in §2.1's breaker configuration.
- Envoy Proxy. *Outlier detection and circuit breakers.*
  https://www.envoyproxy.io/docs/envoy/latest/intro/arch_overview/upstream/outlier
  — reference L7-proxy equivalent to the application-layer router in §2.2.
- Anthropic. *Messages API.*
  https://docs.anthropic.com/en/api/messages — reference for the external
  provider schema used in `_shape_request`.
- OpenAI. *Chat Completions API.*
  https://platform.openai.com/docs/api-reference/chat — reference for the
  OpenAI-schema internal contract.
- vLLM. *OpenAI-compatible server.*
  https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html —
  reference for the internal engine's request schema.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — ML10 (model theft) and ML07 (transfer-learning attack) raise concerns
  about sending prompts referencing proprietary internal fine-tunes to
  external providers; request-class exclusions in §2.1 are the control.
- [mitre-atlas](https://atlas.mitre.org/) — ATLAS techniques around
  availability and data exfiltration via third-party providers inform the
  fallback-governance rules in §5.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline; cross-provider fallback is a "Manage" function
  concern and must be documented, measured, and auditable.
