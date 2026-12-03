# Solution — Exercise 02: Small-Model Co-location on a Single GPU

> Paired learning file: [`lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-02-small-model-co-location-on-single-gpu.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-02-small-model-co-location-on-single-gpu.md)
> Module: `mod-106-multi-model-and-adapter-serving`
> Type: design / infrastructure

## 1. Solution overview

The learner designs a scheme to **run several small models (≤ ~8B) on one
physical GPU** while keeping their failure and performance behaviour
predictable. The exercise is deliberately a design exercise, not an
implementation marathon: the choice between **MIG**, **MPS**, and
**time-slicing** is the real deliverable. Once that choice is made, the
install work is mechanical.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Workload inventory | Table | Each co-located model has a name, parameter count, expected QPS, token budget, and QoS tier |
| B — Sharing-mode decision matrix | Table + prose | MIG / MPS / time-slicing each scored against isolation, flexibility, and GPU family support |
| C — Chosen-mode deployment plan | Manifests + commands | Resource requests, device-plugin flags, and node labels match the chosen mode |
| D — Blast-radius analysis | Written risk map | For each sharing mode, the failure modes that cross the tenancy boundary are enumerated and mitigated |
| E — Fairness / SLO probe | Load-test script + results | Under contention, no tenant starves below its SLO; evidence attached |

### Why "small-model co-location" is its own exercise

Three distinct realities meet on one GPU:

- **Small models leave compute on the table.** A single 7B model served
  with modest batching will typically underfill an H100's SM capacity,
  leaving measurable idle streaming-multiprocessor time at steady state.
  Measure your own workload (DCGM `DCGM_FI_PROF_SM_ACTIVE`) before
  committing to a sharing mode; dedicating a whole H100 to a 1.5B embedder
  is, in most cost models, wasteful.
- **Isolation is not free.** The three sharing modes trade different parts
  of the GPU for different guarantees. The right choice depends on who the
  tenants are (first-party vs. untrusted) and what noisy-neighbour risk is
  acceptable.
- **Observability must survive the share.** DCGM metrics and the engine's
  own SLOs must still distinguish each tenant's load; otherwise the
  co-location is unobservable and alerts fire on the wrong tenant.

This exercise fixes the decision up front; every subsequent exercise in
the module assumes the chosen mode (e.g., exercise 05's isolation drill
assumes a specific tenancy boundary).

## 2. Worked answer — implementation

### 2.1 Workload inventory (artefact A)

| Model | Role | Params | Context | Peak QPS | Avg output tokens | QoS tier |
|---|---|---|---|---|---|---|
| `support-chat` | Customer-facing streaming chat | 8B | 8 k | 12 rps | 220 | **A** — p99 TTFT ≤ 400 ms, cannot starve |
| `embedding-small` | Vector embedder for RAG indexing | 0.3B | 2 k | 300 rps | 1 (embedding) | **B** — batch tolerant, 200 ms p99 is fine |
| `classifier-safety` | Policy classifier in front of generation | 1.5B | 4 k | 50 rps | 4 | **B** — p99 ≤ 150 ms, bursty |
| `summariser-batch` | Nightly summary job | 7B | 32 k | 2 rps | 600 | **C** — latency irrelevant, runs off-peak |

QoS tiers are the lever that drives the decision in §2.2. Tier A is
latency-critical and cannot absorb jitter; tier B is bursty but
throughput-tolerant; tier C is batch.

### 2.2 Sharing-mode decision matrix (artefact B)

The three ways to share an NVIDIA GPU on Kubernetes, from the NVIDIA GPU
Operator and Kubernetes device-plugin documentation:

| Dimension | **MIG** (Multi-Instance GPU) | **MPS** (Multi-Process Service) | **Time-slicing** |
|---|---|---|---|
| **Isolation** | Hardware partition — separate SM / memory partitions enforced in silicon | Spatial sharing — concurrent kernels from different processes, single address space | Temporal sharing — each process gets the whole GPU in time slices |
| **Fault domain** | A MIG instance crash is contained to that instance | A crashing process can impact the shared GPU context | A crashing process fails its slice; the next slice runs normally |
| **Memory accounting** | Per-instance HBM, scheduler-enforced | Shared HBM; one process can starve others for HBM | Shared HBM; each slice sees the full device |
| **GPU family support** | H100, A100, A30, (newer DGX / Hopper / Ampere lines) | All modern NVIDIA server GPUs | All modern NVIDIA GPUs |
| **Instance granularity** | Fixed profiles (e.g. 1g.10gb, 2g.20gb on A100) | Flexible | Flexible |
| **Overhead** | Low — hardware partition | Low — shared context, moderate scheduling overhead | Moderate — context switches on every slice |
| **Right for which tier** | Tier A workloads that require isolation under contention | Tier B workloads that tolerate interference for better utilization | Tier C batch work, dev / preview tenants |

Decision for this workload set:

- `support-chat` (Tier A) → **MIG instance** (e.g. 3g.40gb on an H100 or
  similar) sized to its KV-cache + weights working set. Isolation under
  contention is the governing requirement.
- `embedding-small` + `classifier-safety` (Tier B) → **MPS** on a second
  MIG instance (or the remaining partition on the same GPU). They share
  compute; their aggregate footprint fits inside one MIG slice.
- `summariser-batch` (Tier C) → **time-slicing** on the Tier-B partition
  during off-peak windows, or a separate low-cost node pool when the Tier-A
  SLO is at risk.

Why not pure MPS for everything: MPS does not isolate memory. A TTFT
regression in `support-chat` caused by `embedding-small` allocating a
larger-than-expected working set is invisible until the SLO burns.

Why not pure MIG for everything: MIG partitions are **statically sized**.
Tier-B workloads that burst hot will stall inside their partition rather
than borrow headroom from a quieter one. MIG is the right tool when the
*sustained* envelope is bounded.

Why not pure time-slicing: time-slicing gives each slice the whole GPU for
a window; latency variance is unacceptable for Tier A.

(Validate the specific MIG profile against the exact GPU model; consult
NVIDIA's MIG profile table for your device before pinning a profile name.)

### 2.3 Deployment plan (artefact C)

Three decisions wire into the cluster:

#### 2.3.1 Node labels

```
nvidia.com/mig.capable=true
nvidia.com/mig.strategy=mixed
nvidia.com/gpu.product=<SKU>-SXM5-80GB
tenancy=tier-a         # on one node pool
tenancy=tier-b         # on another
```

Tier-A pods use `nodeSelector: tenancy=tier-a` and request a specific MIG
profile. Tier-B pods go to the mixed-MPS node pool.

#### 2.3.2 GPU Operator `ClusterPolicy` excerpt

```yaml
migManager:
  enabled: true
  config:
    name: default-mig-parted-config
    default: all-balanced       # or custom profile per node pool

sandboxDevicePlugin:
  enabled: false                # we are not running passthrough VMs

devicePlugin:
  enabled: true
  config:
    name: time-slicing-config   # created below for Tier C only

mps:
  enabled: true                 # control-daemon for Tier B
```

Device-plugin config for time-slicing (Tier C only — scoped by label):

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: time-slicing-config
  namespace: gpu-operator
data:
  tier-c: |-
    version: v1
    flags:
      migStrategy: none
    sharing:
      timeSlicing:
        resources:
          - name: nvidia.com/gpu
            replicas: 4           # 4 virtual GPUs per physical device
```

#### 2.3.3 Pod specs

**Tier-A (MIG 3g.40gb):**

```yaml
# support-chat deployment excerpt
resources:
  limits:
    nvidia.com/mig-3g.40gb: 1
nodeSelector:
  tenancy: tier-a
tolerations:
  - key: nvidia.com/gpu
    operator: Exists
```

**Tier-B (MPS on a 2g.20gb instance, shared by the two engines):**

```yaml
# classifier-safety deployment excerpt — identical shape for embedding-small
resources:
  limits:
    nvidia.com/mig-2g.20gb: 1     # MPS control daemon handles multi-process share
nodeSelector:
  tenancy: tier-b
env:
  - name: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE
    value: "50"                   # soft cap; see MPS docs for semantics
```

**Tier-C (time-sliced virtual GPU):**

```yaml
# summariser-batch cronjob excerpt
resources:
  limits:
    nvidia.com/gpu: 1             # a time-sliced replica, not the whole physical GPU
nodeSelector:
  tenancy: tier-c
```

### 2.4 Blast-radius analysis (artefact D)

For each sharing mode, the failure modes that **cross the tenancy boundary**:

| Mode | Cross-tenant failure modes | Mitigation |
|---|---|---|
| **MIG** | Driver-level fault in a shared parent GPU (XID 48 ECC, etc.) can take down all instances on that physical GPU. | Alert on `DCGM_FI_DEV_XID_ERRORS` per `GPU-UUID`; drain the node automatically — see mod-109 ex 05 for the drain pattern. |
| **MPS** | One process allocating a runaway KV-cache starves the others for HBM. Not caught by MIG's partition. | Pin max-model-len / max-num-batched-tokens per engine; alert on `DCGM_FI_DEV_FB_USED` approaching the MIG instance limit. |
| **MPS** | Process A's bug corrupts the shared CUDA context, all processes under the MPS control daemon hit undefined behaviour. | Treat MPS tenants as a shared-fate unit. Do not co-locate tenants from different trust domains under one MPS daemon. |
| **Time-slicing** | A slice uses the whole GPU, so a kernel panic from any slice user takes down the device for all time-sliced users. | Use time-slicing only for internal batch work; keep customer traffic on MIG. |
| **All modes** | A tenant's adapter / model has a vulnerability (e.g., resource-exhaustion prompt — ATLAS `AML.T0034` Resource Exhaustion) that affects shared capacity. | Admission controls: max-tokens cap, timeout, concurrency per tenant. |
| **All modes** | Telemetry gaps: a tenant's load is attributed to the wrong tenant on a shared GPU. | Label every DCGM time-series with `GPU-UUID`, `GPU-I-ID` (MIG), and application-level `tenant_id`. |

Cross-tenant trust — a hard rule that falls out of this table: **MPS and
time-slicing should not cross trust boundaries.** Co-locating a first-party
and an untrusted third-party tenant under MPS means they share a CUDA
context and, functionally, a fate. Only MIG provides a hardware boundary
appropriate for cross-trust co-location.

### 2.5 Fairness / SLO probe (artefact E)

Prove that under contention, the Tier-A SLO survives. Drive this probe
against both MIG and MPS tenancies in parallel for 10 minutes:

```python
# contention_probe.py (sketch)
# Load pattern: steady 12 rps on support-chat, spike embedding-small from
# 50 to 600 rps for a 2-minute window in the middle, keep classifier-safety
# at 50 rps. Record per-request end-to-end latency and TTFT.
```

Pass criteria:

- `support-chat` p99 TTFT stays within SLO budget during the burst.
- `embedding-small` p99 latency may rise during the burst but recovers
  within 60 s of the burst ending.
- No OOM in any engine; DCGM `DCGM_FI_DEV_FB_USED` per instance stays
  below 90 % of its instance capacity.

Capture the DCGM graphs grouped by `GPU-UUID` **and** `GPU-I-ID`. The
MIG-grouping requirement is not optional — flat dashboards hide
cross-instance contention (see mod-109 ex 01 common mistakes).

## 3. Validation steps

1. **Inventory is complete.** Every co-located workload has params, QPS,
   token budget, and QoS tier.
2. **Decision matrix explains every row.** The MIG / MPS / time-slicing
   table is populated and each workload maps to a mode with a documented
   reason (not just a preference).
3. **Deployment matches the decision.** Node labels, taints, `ClusterPolicy`,
   and pod resource requests are consistent with the chosen mode. Tier-A
   pods only schedule on MIG partitions.
4. **Blast-radius analysis is specific.** The risk table names the cross-
   tenant failure modes for each mode in use and attaches a mitigation.
5. **Probe passes.** The contention probe (§2.5) ran, data is attached,
   and Tier-A SLOs held during the burst.
6. **DCGM labels are correct.** Metrics are grouped by `GPU-UUID` and
   `GPU-I-ID` on MIG nodes.
7. **Cross-trust rule enforced.** No MPS or time-sliced tenant crosses a
   trust boundary with another in the same control-daemon / replica set.

## 4. Rubric / review checklist

Score each item 0 / 1 / 2. Passing: ≥ 10 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Workload inventory assigns each model a QoS tier with a measurable SLO | 2 |
| 2 | Decision matrix compares MIG vs MPS vs time-slicing on isolation, fault domain, and memory accounting | 2 |
| 3 | Chosen mode(s) are justified against the inventory, not chosen by default | 2 |
| 4 | Deployment manifests pin resource requests to MIG profiles or time-slice replicas | 2 |
| 5 | Blast-radius analysis names cross-tenant failure modes per mode with mitigations | 2 |
| 6 | Cross-trust co-location rule is stated and enforced in the design | 2 |
| 7 | Probe data demonstrates Tier-A SLO holds under Tier-B burst | 2 |
| 8 | DCGM dashboards group by `GPU-UUID` AND `GPU-I-ID` on MIG | 2 |

## 5. Common mistakes

- **Defaulting to MPS "because it's flexible".** MPS is a useful tool but
  it is **not** an isolation boundary. A noisy neighbour will eat your
  TTFT. Pick MPS when the sharing peers are cooperative and the workload
  mix is well-understood, not as a universal answer.
- **Picking a MIG profile from the first SKU you see.** MIG profiles are
  device-specific (A100 vs H100 vs H200 vs Blackwell). An exercise written
  for A100 profiles (1g.5gb, 2g.10gb, 3g.20gb, 7g.40gb) does not translate
  directly to H100 (1g.10gb, 2g.20gb, 3g.40gb, 7g.80gb). Verify the exact
  profile list for the deployed GPU family.
- **Ignoring HBM sizing per instance.** The engine's weights + activations
  + KV-cache working set must fit in the MIG partition. A 7B model in bf16
  weights alone is ~14 GB; add KV for the target context length (which
  grows linearly in context × layers × heads) before choosing a profile.
- **Co-locating cross-trust tenants under MPS.** Even if both tenants are
  "yours", mixing internal and third-party traffic under one CUDA context
  is a lateral-movement surface. Draw the boundary at MIG or at the
  physical node.
- **Not pinning `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`.** Under MPS, a single
  process can request the whole GPU's threads. Pin the per-process cap so
  the shared tenancy actually shares.
- **Serving a Tier-A SLO off a time-sliced replica.** Time-slicing gives
  each slice the whole GPU for a window; tail-latency variance is
  unbounded. Time-slicing is for batch, not interactive.
- **Un-labelled metrics.** Flat `DCGM_FI_*` dashboards on a MIG-enabled
  node double- or under-count instances. Group by `GPU-UUID` and
  `GPU-I-ID`; add `tenant_id` from the application layer.
- **One-time contention test.** The probe in §2.5 needs to be part of the
  on-call runbook; contention patterns shift as workloads evolve. Schedule
  it monthly.

## 6. References

- NVIDIA. *Multi-Instance GPU User Guide.*
  https://docs.nvidia.com/datacenter/tesla/mig-user-guide/ — official
  reference for MIG profiles per GPU family, hardware isolation claims,
  and reconfiguration procedures.
- NVIDIA. *Multi-Process Service (MPS) Documentation.*
  https://docs.nvidia.com/deploy/mps/ — authoritative description of the
  MPS control daemon, the `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` knob, and
  the shared-context semantics referenced in §2.4.
- NVIDIA. *GPU Operator — GPU Sharing.*
  https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html
  — operator-level reference for MIG strategy, MPS enablement, and
  time-slicing configuration on Kubernetes.
- Kubernetes. *Scheduling GPUs.*
  https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/ — upstream
  device-plugin contract and the `nvidia.com/gpu` / `nvidia.com/mig-*`
  resource names.
- NVIDIA. *Data Center GPU Manager (DCGM) User Guide.*
  https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/overview.html
  — metric definitions and MIG-aware labels relied on in §2.5.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — co-locating tenants across trust boundaries is a surface for
  ML05-style tampering and lateral issues; the design decision in §2.4
  responds to this control family.
- [mitre-atlas](https://atlas.mitre.org/) — `AML.T0034 Resource
  Exhaustion` and adjacent techniques directly motivate the admission
  controls (per-tenant concurrency, max-tokens, timeouts) listed in the
  blast-radius table.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  the **Manage** function requires that shared infrastructure boundaries
  be documented and that fault-domain reasoning is part of the risk
  register. The decision matrix in §2.2 is that documentation.
