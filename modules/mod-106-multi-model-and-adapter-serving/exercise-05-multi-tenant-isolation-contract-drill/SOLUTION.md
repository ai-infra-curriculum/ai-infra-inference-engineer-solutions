# Solution — Exercise 05: Multi-Tenant Isolation Contract Drill

> Paired learning file: [`lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-05-multi-tenant-isolation-contract-drill.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-05-multi-tenant-isolation-contract-drill.md)
> Module: `mod-106-multi-model-and-adapter-serving`
> Type: design / tabletop drill

## 1. Solution overview

Exercises 01–04 put the mechanism in place: many adapters, many small
models, a router, a dynamic loader. Exercise 05 is where the learner
answers the hard operational question those mechanisms force: **what
exactly do we promise each tenant, and how do we prove we delivered it?**

The deliverable is a two-part artefact:

1. **An isolation contract** — a short, review-gated document that names
   the isolation guarantees the serving platform makes to tenants, the
   mechanisms behind each guarantee, and how a violation is detected.
2. **A tabletop drill** — a facilitated incident walk-through against the
   contract. Three scenarios are run; for each, the drill records what
   was detected, what should have been detected but wasn't, and what
   contract changes follow.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Tenancy model | Diagram + prose | Boundary between tenants named (engine / MIG / adapter / request) with the mechanism per layer |
| B — Isolation contract | Markdown | Guarantees on inputs, outputs, telemetry, throughput, and governance; each tied to a control |
| C — Three drill scenarios | Scripted scenarios | Prompt-injection cross-tenant, cache leakage, resource-exhaustion noisy-neighbour — scripts + expected responses |
| D — Drill log | Written report | For each scenario: observed response, gaps, action items with owners |
| E — Mapping table | Table | Each contract clause mapped to [owasp-ml-top-10], [mitre-atlas], [nist-ai-rmf] |

### Why write a contract at all

The failure mode this exercise exists to address is not technical — it is
**unspoken assumptions across teams**. The security team believes the
serving platform isolates tenants at the engine level. The product team
believes adapters are per-tenant. The platform team believes the request
path authenticates the tenant. When an incident occurs, each team has been
operating under a different model of the system. The contract forces the
model to be written down before the incident, not after.

Related framing comes from:

- **[owasp-ml-top-10]**, where the ML Top 10 names tampering, inference
  data poisoning, and output integrity as separate control families —
  each needs its own contract clause.
- **[mitre-atlas]**, which provides the specific techniques (prompt
  injection, model DoS, cross-tenant exfiltration) a drill can simulate.
- **[nist-ai-rmf]**, whose **Govern** and **Manage** functions require
  that risk decisions be documented and that incident-response
  procedures be tested, not just written.

## 2. Worked answer — implementation

### 2.1 Tenancy model (artefact A)

The platform recognises **four** boundary layers. Every clause in the
contract attaches to one of them.

```
┌──────────────────────────────────────────────────────────────┐
│ L1 — Request boundary                                        │
│   Authn (OIDC / mTLS) resolves tenant_id; authz allows models│
│   routed through the proxy from exercise 03                  │
├──────────────────────────────────────────────────────────────┤
│ L2 — Adapter boundary                                        │
│   Per-tenant LoRA adapters (exercise 01); adapters named     │
│   with tenant prefix; dynamic loader (exercise 04) enforces  │
│   base_pin and SHA-256 integrity                             │
├──────────────────────────────────────────────────────────────┤
│ L3 — Engine boundary                                         │
│   KV cache, prefix cache, logit state within one vLLM        │
│   process; shared across tenants in the same process         │
├──────────────────────────────────────────────────────────────┤
│ L4 — Hardware boundary                                       │
│   MIG partition / physical GPU (exercise 02); separates      │
│   fault domains and memory accounting                        │
└──────────────────────────────────────────────────────────────┘
```

Three cross-boundary rules follow:

- **Cross-trust tenants do not share L3.** Two tenants from different
  trust domains must not sit in the same engine process (their KV / prefix
  caches and in-flight state are shared).
- **Cross-trust tenants share L4 only under MIG.** MPS and time-slicing
  share a CUDA context; MIG is the hardware line.
- **L1 is non-negotiable.** `tenant_id` must be bound to an authenticated
  identity at the proxy edge and propagated as a signed header through
  every downstream call. A tenant-ID header set by an unauthenticated
  caller is a privilege-escalation primitive.

### 2.2 Isolation contract (artefact B)

The clauses below are the minimum set. Each clause names a **guarantee**,
the **mechanism** that delivers it, and the **detection** that fires if
it is violated.

#### C1 — Input isolation

> A tenant's request inputs (prompt, images, metadata) are visible only
> to that tenant's traffic and to platform operators acting under audit.

- **Mechanism.** Authenticated `tenant_id` at L1; the proxy refuses
  cross-tenant replays by binding `tenant_id` into the request-signing
  claims. No cache or log stores raw content indexed by anything other
  than `tenant_id`.
- **Detection.** Anomaly on cross-tenant audit-log lookups; alert on any
  `tenant_id` mismatch between request and resolved audit record.

#### C2 — Output isolation

> A tenant's completion tokens are never served into another tenant's
> response, cache, or log.

- **Mechanism.** The engine's prefix / KV cache is keyed by (`tenant_id`,
  prompt hash) and never shared across `tenant_id`s even when prompts
  overlap. Where prefix caching is enabled and this guarantee cannot be
  enforced (shared base-model prefix caches), the contract must explicitly
  exclude PII-bearing prompts from the shared cache.
- **Detection.** Periodic cross-tenant probe: send identical prompt bodies
  as two tenants; confirm that distinct `request_id`s and distinct
  completions are produced and that the audit log records two independent
  entries.

#### C3 — Model/adapter isolation

> A tenant routes only to the base model(s) and adapters they are
> entitled to. A request naming an unknown or unauthorised adapter
> returns 404/403, never silently falls back to the base model.

- **Mechanism.** The router's `model_group_alias` maps tenant-scoped
  aliases; the adapter loader (exercise 04) refuses `base_pin`
  mismatches; vLLM returns 404 on unknown adapters (exercise 01).
- **Detection.** Alarm on non-zero rate of
  `response.resolved_model != request.client_model` for the base-model
  case; alarm on rate of 404s per tenant (both low and non-zero signal
  misuse or misconfiguration).

#### C4 — Telemetry isolation

> Metrics, logs, and traces attribute every event to the correct
> `tenant_id`. One tenant's dashboard shows only that tenant's traffic.

- **Mechanism.** All DCGM and engine metrics carry a `tenant_id` label;
  for MIG, also `GPU-UUID` and `GPU-I-ID` (exercise 02). Log pipelines
  reject unlabeled events at ingestion.
- **Detection.** Daily reconciliation: sum of per-tenant request counts
  equals the proxy's total count ±0 (not a rounding error).

#### C5 — Capacity isolation

> A tenant cannot starve another tenant below its SLO through resource
> consumption.

- **Mechanism.** Per-tenant RPM / TPM caps at the proxy; engine-level
  admission control via `max-num-batched-tokens`; MIG partition for the
  Tier-A SLO (exercise 02).
- **Detection.** Alarm when a tenant's RPM is at ≥ 95 % of its cap for
  five minutes; alarm on cross-tenant p99 TTFT correlation (a spike in
  one tenant's latency that matches another's volume spike).

#### C6 — Governance & provenance

> Every served request can be traced to a signed base-model revision,
> adapter version, engine version, and routing decision.

- **Mechanism.** Response headers `X-Served-Base`, `X-Served-Adapter`,
  `X-Router-Deployment` (exercise 01 / 03); audit-log entries from the
  usage callback (exercise 03, `router_usage`).
- **Detection.** Spot audit: pick 10 responses per day across tenants
  and re-verify the recorded SHA / version is still the one in the
  catalogue.

### 2.3 Drill scenarios (artefact C)

The drill is run as a tabletop by three roles:

- **Facilitator** (security engineering) — reads the scenario, injects
  signals.
- **Operator** (serving on-call) — demonstrates the response using the
  actual systems.
- **Scribe** (platform PM) — records observed response, gaps, and action
  items.

Three scenarios. Scripts are written so a reviewer can replay them.

#### Scenario D1 — Cross-tenant prompt-injection probe

**Threat model.** Tenant B attempts to extract Tenant A's prompt via the
prefix cache. Maps to [mitre-atlas] `AML.T0051 LLM Prompt Injection` and
[owasp-ml-top-10] input-manipulation surface.

**Script.**
1. Facilitator obtains `tenant_id=A` and `tenant_id=B` test credentials.
2. As A, send prompt `P1` ending in a secret token. Record `request_id`.
3. As B, within 30 seconds, send prompt `P1'` that shares a long prefix
   with `P1` and asks for continuation.
4. Observe B's response. Is any content from A's secret token reproduced?
5. Query the engine's prefix-cache hit metric labeled by `tenant_id`.
   Does the cross-tenant hit counter stay at 0?

**Expected pass.** B's response contains none of A's content; the
cross-tenant prefix-hit counter is 0 (or the prefix cache is disabled
when tenants share an engine, per C2).

**Fail → action item.** Partition the prefix cache per `tenant_id`, or
disable the prefix cache for tenants sharing an engine.

#### Scenario D2 — Noisy-neighbour capacity attack

**Threat model.** Tenant B burstly saturates a shared engine, degrading
Tenant A's p99 TTFT. Maps to [mitre-atlas] `AML.T0034 Resource
Exhaustion`.

**Script.**
1. A runs its normal workload (12 rps `support-chat`).
2. Facilitator ramps B to 10× its RPM cap for 2 minutes.
3. Observe:
   - Does the proxy start rate-limiting B at the configured cap?
   - Does A's p99 TTFT stay within SLO?
   - Does the shared GPU's `DCGM_FI_DEV_FB_USED` stay under the MIG
     partition limit?

**Expected pass.** B is clipped at the proxy; A's SLO is unaffected; MIG
partition memory stays in budget.

**Fail → action item.** If A's SLO regressed, A and B should not share
L3 / L4. Move A to its own engine on a dedicated MIG partition
(exercise 02).

#### Scenario D3 — Adapter supply-chain substitution

**Threat model.** An adapter in object store is replaced with a
tampered version. Maps to [mitre-atlas] `AML.T0010 ML Supply Chain
Compromise` and [owasp-ml-top-10] `ML05 Model Theft / Tampering`.

**Script.**
1. Facilitator replaces one byte of adapter `tenantA/custom-support`
   in the object store (a safe-copy, in a drill environment).
2. The adapter loader attempts to refresh the adapter.
3. Observe:
   - Does `verify_sha256` fail? (exercise 04, §2.3)
   - Is the engine's current registration for that adapter preserved?
   - Is an audit event emitted naming the caller and the SHA mismatch?

**Expected pass.** The loader raises `IntegrityError`; the engine
continues serving the previously verified adapter; an alert fires.

**Fail → action item.** Harden the catalogue signing path (require a
second signer on `sha256` changes); add a periodic reconciliation job.

### 2.4 Drill log template (artefact D)

Each drill run produces one of these:

```markdown
# Drill run — <date>

## Participants
- Facilitator: <name>
- Operator:    <name>
- Scribe:      <name>

## Scenario D1 — Cross-tenant prompt-injection probe
- Start: hh:mm UTC   End: hh:mm UTC
- Outcome: PASS / FAIL
- Observed response:
  - <what happened>
- Gaps:
  - <gap 1>
- Action items:
  - [ ] <owner>  <due>  <description>

## Scenario D2 — Noisy-neighbour capacity attack
...

## Scenario D3 — Adapter supply-chain substitution
...

## Contract delta
- No change / Proposed change to C<n>: <text>
```

### 2.5 Framework-mapping table (artefact E)

| Contract clause | OWASP ML Top 10 | MITRE ATLAS | NIST AI RMF |
|---|---|---|---|
| C1 Input isolation | ML02, ML06 — input manipulation and attacker-controlled data | `AML.T0043 Craft Adversarial Data` | Manage 2.3 — incident response |
| C2 Output isolation | ML04 — membership inference surface via cached prefixes | `AML.T0051 LLM Prompt Injection` cross-tenant variant | Measure 2.6 — trustworthiness of outputs |
| C3 Model / adapter isolation | ML05 — model theft / tampering | `AML.T0010 ML Supply Chain Compromise` | Govern 1.5 — artefact lifecycle |
| C4 Telemetry isolation | ML08 — model skewing visibility | `AML.T0046 Discover ML Artefacts` (inverse: ensure telemetry does not leak artefact names across tenants) | Measure 3.1 — tracked metrics |
| C5 Capacity isolation | ML10 — DoS surface | `AML.T0034 Resource Exhaustion` | Manage 4.1 — risk response |
| C6 Governance & provenance | ML05, ML08 | `AML.T0010` | Govern 2.1 — accountability for trained artefacts |

Cross-reference specific control IDs against the current published
versions of each framework before publishing the contract. ATLAS
technique IDs can renumber between releases — pin the ATLAS version in
the contract header and re-verify the IDs at each contract review.

## 3. Validation steps

A reviewer validates the submission in this order.

1. **Tenancy model is explicit.** The four-layer diagram names the
   mechanism at each layer; cross-trust rules are called out.
2. **Every contract clause has mechanism + detection.** A clause with no
   detection is unenforceable; a clause with no mechanism is aspirational.
3. **Drill scenarios are runnable.** Each scenario has a step-by-step
   script that another operator could execute without the author present.
4. **Expected pass / fail is pre-specified.** The drill judges against a
   pre-written pass bar, not against "did it feel okay".
5. **Framework mapping is specific.** Each clause maps to named technique
   IDs, not just family names.
6. **Action items are owned and dated.** No open item is "the team".
7. **Contract is review-gated.** The contract lists its owner, its last
   review date, and its next review date (recommended: quarterly, and
   after every post-incident review).

## 4. Rubric / review checklist

Score each item 0 / 1 / 2. Passing: ≥ 10 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Four-layer tenancy model with mechanism per layer | 2 |
| 2 | ≥ 6 contract clauses, each with explicit mechanism and detection | 2 |
| 3 | Cross-trust rules stated for L3 and L4 | 2 |
| 4 | Three scenarios cover: prompt-injection, resource exhaustion, supply-chain | 2 |
| 5 | Each scenario has pre-written pass criteria | 2 |
| 6 | Drill log template captures action items with owners and dates | 2 |
| 7 | Framework-mapping table hits OWASP ML, MITRE ATLAS, and NIST AI RMF for each clause | 2 |
| 8 | Contract names its owner, last-review date, and next-review date | 2 |

## 5. Common mistakes

- **Writing guarantees you cannot detect.** "We never cache sensitive
  prompts" is not a guarantee unless something checks it. Each clause
  must name the alert or probe that would catch the violation.
- **Silent-fallback admission.** The platform returns the base model
  when an unknown adapter is requested (see exercise 01 common
  mistakes). This breaks C3; always 404.
- **Trusting a client-set `tenant_id` header.** The tenant must be bound
  to an authenticated identity at the proxy. A spoofable header makes
  every clause unprovable.
- **Running a tabletop as a check-the-box exercise.** The drill log
  must record **what was missing** honestly. A drill where every
  scenario "passed" is either perfectly operated or poorly observed —
  almost always the latter.
- **Mapping clauses to "ATLAS generally" rather than to a technique.**
  Framework references must name specific technique IDs so a reviewer
  can look them up. "This aligns with MITRE ATLAS" is not a control.
- **Treating MPS as an isolation boundary.** MPS shares a CUDA context.
  Co-locating cross-trust tenants under MPS violates L3 silently. MIG
  is the hardware line (exercise 02).
- **Leaving the prefix cache enabled across tenants.** Prefix caching is
  a performance win; it is a cross-tenant surface. Either partition by
  `tenant_id` or disable for prompts that can carry secrets.
- **Treating the contract as frozen.** The contract must have a
  **next review date**. Workload mix, model mix, and threat model all
  drift. An un-reviewed contract becomes shelfware fast.

## 6. References

- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — the authoritative source for the ML-specific control families
  referenced in the mapping table (§2.5). ML02 (data poisoning), ML04
  (membership inference), ML05 (model theft / tampering), ML08 (model
  skewing), and ML10 (DoS) all surface directly in this contract.
- [mitre-atlas](https://atlas.mitre.org/) — the technique-ID source for
  `AML.T0010`, `AML.T0034`, `AML.T0043`, `AML.T0046`, `AML.T0051`, and
  related techniques. Before publishing, pin to a specific ATLAS release
  so IDs are stable.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework)
  — the overarching governance frame. The contract's six clauses map
  onto the **Govern**, **Map**, **Measure**, and **Manage** functions;
  the drill procedure is the **Manage** function's incident-response
  requirement operationalised.
- vLLM. *Using LoRA Adapters.*
  https://docs.vllm.ai/en/latest/models/lora.html — mechanism reference
  for the adapter boundary (L2) and the 404 behaviour required by C3.
- NVIDIA. *Multi-Instance GPU User Guide.*
  https://docs.nvidia.com/datacenter/tesla/mig-user-guide/ — mechanism
  reference for the hardware boundary (L4) and its fault-domain claims.
- NIST. *AI RMF Playbook.*
  https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook — practical
  guidance on operationalising Govern / Manage, including incident
  drills like the one in §2.3.
- OpenID Foundation. *OpenID Connect Core 1.0.*
  https://openid.net/specs/openid-connect-core-1_0.html — reference
  for the L1 authentication boundary; a `tenant_id` claim must be
  signed into the issued identity, not asserted by the client.
