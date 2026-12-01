# Solution — Exercise 04: Cold-Start and Warm-Pool Strategy

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-04-cold-start-and-warm-pool-strategy.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-04-cold-start-and-warm-pool-strategy.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: design / strategy

## 1. Solution overview

The HPA from [[exercise-02-hpa-on-queue-depth-and-ttft-p99]] can decide that
"we need two more replicas right now" in 30 seconds. But a *new* inference
pod is not available in 30 seconds — it must be scheduled on a node, pull a
~15 GiB container image, initialize the driver, download or mount weights,
load them into HBM, capture CUDA graphs, warm the first few decode steps,
and only then take traffic. That gap — the **cold-start budget** — is the
reason HPA alone doesn't fix latency under burst.

This exercise asks the learner to produce a defensible **cold-start +
warm-pool strategy**: a budget for each cold-start phase, a plan to shrink
the phases that can be shrunk, and a warm-pool policy that hides the
phases that can't be.

The four artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Cold-start budget | Table + swimlane | Each phase has an owner (platform / image / engine), a measured duration, and a target duration after mitigations |
| B — Readiness contract | Probe spec + PromQL | `readinessProbe` gates on **engine-warm**, not on HTTP port open; Prometheus sees the pod only after warm-up completes |
| C — Warm-pool design | Kubernetes manifests (overprovision pods + priority class) | Overprovision pods consume capacity at `priorityClass < 0`; real pods evict them within ~1 scheduler tick |
| D — Scaling-policy tie-in | Decision doc | How many warm standby replicas vs. nodes, how often the pool is refilled, and when to prefer predictive scaling over reactive |

Cold-start is a **budget**, not a bug. The strategy is to split the budget
into phases, pay the ones you can in advance, and admit the irreducible
remainder as the latency floor of a scale-up event.

### The cold-start phases, concretely

For a single-GPU inference pod on a cluster with the GPU Operator from
[[exercise-01-gpu-operator-and-dcgm-base-install]]:

| Phase | What happens | Shrinkable by | Typical floor |
|---|---|---|---|
| **1. Pod scheduled** | Scheduler finds a node with GPU + taints tolerated | Cluster Autoscaler / Karpenter; warm nodes | Scheduler tick (~1 s) if a node is ready; minutes if a node must be provisioned |
| **2. Image pull** | Pull engine image + userland libs | Image pre-pull DaemonSet; local image cache; smaller image | Image size / registry bandwidth; typically tens of seconds to several minutes on first pull |
| **3. Container start + driver handshake** | Container runtime creates cgroup, mounts GPU devices, nvidia-container-runtime attaches driver | Already-warm driver DaemonSet (Operator) | Few seconds |
| **4. Weight fetch / mount** | Weights fetched from object store or mounted from local PV | Local PV; pre-staged weights on node; chunked download | Weight-size / IO-bandwidth-bound; often the single largest phase |
| **5. Weight load to HBM** | Engine mmaps weights, copies to GPU | SSD read speed; HBM copy bandwidth | Seconds for 7B; tens of seconds for 70B class |
| **6. CUDA graph capture** | Engine traces decode-step CUDA graph for each batch size | Enabled by default on vLLM; one-time per shape bucket | Few seconds; proportional to `max-num-seqs` × graph-capture-sizes |
| **7. First decode warm** | First real request pays JIT + tokenizer warm costs | Synthetic warm-up request before taking traffic | Fraction of a second once CUDA graph exists |

Measure each phase on the learner's own fleet; the "typical floor" column
is a reference scale, not a commitment.

### The strategy, in one sentence

**Pre-pay phases 1–5 with a warm pool; mask phases 6–7 with a warm-up
hook; gate readiness on the engine's own warm signal.**

Each of the three clauses maps to one of the artefacts above.

## 2. Implementation — worked design

### 2.1 Cold-start budget (artefact A)

Produce the table from §1 with measured numbers from the learner's cluster
and a target after mitigations. Example shape:

| Phase | Measured (no mitigation) | Target (after plan) | Mitigation |
|---|---|---|---|
| 1. Pod scheduled | 35 s (new node) | 2 s | Pre-warmed node pool with 2 standby nodes |
| 2. Image pull | 240 s (first pull) | 5 s | Pre-pull DaemonSet, image on local disk |
| 3. Container start | 4 s | 4 s | Operator-provided driver already warm |
| 4. Weight fetch | 180 s (S3 cold) | 15 s | Weights on local SSD; signed URL pre-fetched |
| 5. Weight load | 25 s | 25 s | Irreducible (HBM copy bandwidth) |
| 6. CUDA graph capture | 20 s | 20 s | Not blocked on traffic; happens in readiness gate |
| 7. First decode warm | 3 s | 3 s | Synthetic warm-up request in a `postStart` hook |
| **Total** | **~8 min** | **~75 s** | — |

A reviewer scores this on whether each row has a concrete mitigation and
an honest "irreducible" admission where appropriate.

### 2.2 Readiness contract (artefact B)

The readiness probe is the single most abused control in Kubernetes
inference. A naive `httpGet: /health` returns 200 the moment the HTTP
server comes up, which is *before* phases 5–7 complete. The HPA then
counts the pod as "serving", traffic flows in, and the first N requests
on the new replica blow TTFT.

The fix: expose a **warm** endpoint from the engine that returns 200 only
after the warm-up request in §2.3 has completed.

```python
# Inside the serving wrapper around vLLM / SGLang / your engine runtime
import threading, httpx
from fastapi import FastAPI, Response

app = FastAPI()
_warm = threading.Event()

@app.get("/livez")
def livez():
    return Response(status_code=200)

@app.get("/readyz")
def readyz():
    if _warm.is_set():
        return Response(status_code=200)
    return Response(status_code=503, content="warming")

def do_warmup():
    # Called after the engine imports weights and captures CUDA graphs.
    # One request per shape bucket we actually serve.
    for prompt_tokens in (32, 512, 2048):
        httpx.post(
            "http://127.0.0.1:8000/v1/completions",
            json={"model": MODEL, "prompt": "warm " * prompt_tokens,
                  "max_tokens": 16, "temperature": 0.0},
            timeout=180,
        )
    _warm.set()

threading.Thread(target=do_warmup, daemon=True).start()
```

Pod spec:

```yaml
containers:
  - name: engine
    image: inference/vllm:<pinned>
    startupProbe:
      httpGet: { path: /livez, port: 8000 }
      failureThreshold: 60     # tolerate up to ~5 min of startup
      periodSeconds: 5
    readinessProbe:
      httpGet: { path: /readyz, port: 8000 }
      periodSeconds: 5
      failureThreshold: 3
    livenessProbe:
      httpGet: { path: /livez, port: 8000 }
      periodSeconds: 10
      failureThreshold: 6
```

Three deliberate choices:

- **`startupProbe` long, `readinessProbe` short.** The pod is allowed a
  long window to become ready, but once ready, it must stay ready. The
  startup probe prevents the liveness probe from killing the pod during
  phase 4/5.
- **`/livez` and `/readyz` are distinct.** `/livez` means "the process is
  up"; `/readyz` means "the engine is warm". Confusing them turns
  warm-up hiccups into pod restarts.
- **Warm-up covers the shape buckets we actually serve.** CUDA graphs are
  captured per-shape; warming one shape leaves the others JIT-cold.

Prometheus series to validate:

```promql
# Fraction of pods that are serving (ready) vs. scheduled.
sum(kube_pod_status_ready{namespace="serve", condition="true"})
/
sum(kube_pod_status_phase{namespace="serve", phase="Running"})

# A newly scheduled pod should flash a gap here equal to the cold-start
# budget, not zero.
```

### 2.3 Warm-pool design (artefact C)

Two warm pools, each managed independently:

1. **Warm-pod pool** — overprovisioned replicas of the *actual* serving
   deployment, held at a count higher than the current HPA floor. When
   the HPA scales, it draws from already-warm pods, not from cold pods.
2. **Warm-node pool** — nodes kept `Ready` with the driver, image, and
   weights pre-staged, but no running pod. When a new pod is scheduled,
   it skips phases 1–4.

Kubernetes implements both via the **"pause pod overprovisioning"** pattern
with a negative-priority PriorityClass.

```yaml
# overprovision-priority.yaml
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: overprovision-gpu
value: -1000
preemptionPolicy: PreemptLowerPriority
globalDefault: false
description: >
  Pods with this class occupy GPU capacity until a real workload needs it.
  They are evicted immediately by any pod with higher priority.
```

```yaml
# overprovision-deployment.yaml — one pod per spare GPU slot
apiVersion: apps/v1
kind: Deployment
metadata:
  name: gpu-overprovision
  namespace: serve
spec:
  replicas: 4             # the number of warm standbys we want
  selector:
    matchLabels:
      app: gpu-overprovision
  template:
    metadata:
      labels:
        app: gpu-overprovision
    spec:
      priorityClassName: overprovision-gpu
      tolerations:
        - key: nvidia.com/gpu
          operator: Equal
          value: present
          effect: NoSchedule
      containers:
        - name: pause
          image: registry.k8s.io/pause:3.9
          resources:
            limits:
              nvidia.com/gpu: 1
              memory: 1Gi
```

The Cluster Autoscaler (or Karpenter) sees "4 pending pods requesting
GPUs" and provisions nodes to satisfy them. The overprovision pods take
the GPUs and sit idle. When a real pod from the inference `Deployment`
schedules, the scheduler notices a higher-priority claim, preempts an
overprovision pod, and the real pod binds to an already-warm node with
the image and driver cached — phases 1–3 collapse to seconds.

For phase 4 (weights), pre-stage via a DaemonSet that pulls weights to a
`hostPath` volume or a node-local PVC:

```yaml
# weight-prestage-daemonset.yaml
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: weight-prestage
  namespace: serve
spec:
  selector:
    matchLabels:
      app: weight-prestage
  template:
    metadata:
      labels:
        app: weight-prestage
    spec:
      tolerations:
        - key: nvidia.com/gpu
          operator: Equal
          value: present
          effect: NoSchedule
      containers:
        - name: puller
          image: inference/weight-puller:<pinned>
          env:
            - name: MODEL
              value: "meta-llama/Meta-Llama-3.1-8B-Instruct"
            - name: DESTINATION
              value: "/mnt/weights"
          volumeMounts:
            - name: weights
              mountPath: /mnt/weights
      volumes:
        - name: weights
          hostPath:
            path: /var/lib/inference-weights
            type: DirectoryOrCreate
```

Each inference pod then mounts the same `hostPath` volume read-only; the
engine loads weights from local SSD instead of fetching them from object
store at cold-start.

### 2.4 Scaling-policy tie-in (artefact D)

Now that the warm pool exists, revisit the HPA's `behavior` block from
[[exercise-02-hpa-on-queue-depth-and-ttft-p99]]:

- With warm standbys, **scale-up stabilization can shrink** — a new
  replica is warm in ~75 s, not ~8 min. The HPA can be more reactive.
- Scale-down stabilization stays conservative — a dip followed by a
  resurge means paying node-level warm-up costs if the pool collapsed.
- **Warm-pool size is a function of burst expectations**, not of steady
  state. Budget it from the 95th-percentile request-rate acceleration
  (`d/dt`), not the 95th-percentile request rate. Published guidance on
  burst sizing varies by workload; measure yours.

Predictive vs. reactive:

- **Reactive** (HPA driven by queue + TTFT) is the default; warm pool
  bounds the cold-start cost of each scale event.
- **Predictive** (scheduled scale-up ahead of a known peak) earns its
  keep only when the peak is predictable and the cost of being wrong is
  low: scheduled launches, promotional traffic, cron-driven batches.
  Implement with a `CronJob` that bumps the overprovision deployment's
  `replicas` ahead of the peak.

Keep predictive and reactive *additive*, not in conflict: the predictive
schedule changes the warm-pool size; the HPA still drives the real
deployment.

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Cold-start budget filled.** Each of phases 1–7 has a measured and a
   target duration from the learner's own cluster, not a copy of §2.1.
2. **Mitigation per phase.** Each phase names an owner (platform / image /
   engine) and a concrete mitigation, or admits the phase is irreducible.
3. **Readiness probe gates on engine-warm.** The spec uses a distinct
   `/readyz` endpoint that returns 200 only after warm-up completes. A
   fresh pod's "ready" transition visibly lags its "running" transition
   in Prometheus or `kubectl describe`.
4. **Warm-pod pool present.** Overprovision deployment is running at the
   declared replica count with `priorityClass` set to a negative value.
5. **Preemption works.** Creating a real pod of the inference deployment
   while the fleet is at capacity visibly evicts one overprovision pod
   (observe via `kubectl get events` or an audit log).
6. **Weight pre-stage present.** DaemonSet (or equivalent CSI-driver
   pattern) materializes weights on each GPU node; serving pod mount
   points reference the local path.
7. **Scaling-policy doc.** Artefact D names warm-pool size, refill
   cadence, and the predictive-vs-reactive split with a defensible
   boundary.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 10 / 14.

| # | Item | Points |
|---|---|---|
| 1 | Cold-start budget enumerates all seven phases with measured + target durations | 2 |
| 2 | Each phase has a named owner and a concrete mitigation (or honest "irreducible") | 2 |
| 3 | Readiness contract uses a distinct `/readyz` gated on engine warm-up | 2 |
| 4 | Overprovision pattern with negative PriorityClass is in place and tested | 2 |
| 5 | Weight pre-stage pattern is in place and the engine loads from local storage | 2 |
| 6 | Scaling-policy doc justifies warm-pool size against burst expectations, not steady state | 2 |
| 7 | Predictive vs. reactive distinction is explicit and defensible | 2 |

## 5. Common mistakes

- **Gating readiness on the HTTP port.** The HTTP server is up long before
  the engine is warm. Pods flip to Ready, HPA counts them, and the first
  burst of real traffic finds a cold engine. Distinct `/readyz` tied to
  the warm-up signal is the fix.
- **Warm-up covers only one shape.** CUDA graphs are per-shape (per batch
  size × per sequence length bucket). Warming `prompt=32, batch=1` does
  not prepare the engine for `prompt=4096, batch=32`. Warm the shapes you
  actually serve.
- **Overprovisioning with positive-priority pods.** Any priority ≥ 0
  blocks preemption; the "warm pool" never gives its slots back. Use a
  negative `PriorityClass`.
- **Overprovisioning without the Cluster Autoscaler / Karpenter wired to
  it.** Without a node-provisioning loop, the overprovision pods go
  Pending and the pool exists only in theory. Pair the two.
- **Pre-staging weights into `emptyDir`.** `emptyDir` is per-pod; the
  warm-pool advantage disappears the moment the pod restarts. Use
  `hostPath`, a node-local PVC, or a CSI driver backed by shared storage.
- **Image bigger than it needs to be.** The engine container often
  includes CUDA toolkit, cuDNN variants, Python dev headers, and 1 GiB of
  test data. Strip the image; phase 2 shrinks proportionally.
- **Letting the overprovision pool and the HPA fight.** If the HPA
  thresholds are tight and the overprovision pool is small, the HPA
  scales the inference deployment, the overprovision pool shrinks, the
  overprovision deployment tries to scale back up on its own, and nodes
  flap. Keep the overprovision replicas fixed (or driven by a slow
  schedule); let the HPA own the inference deployment only.
- **Treating cold-start as a one-time cost per deploy.** It is a
  *per-pod* cost; every HPA scale-up, every spot preemption
  ([[spot-preemption-drain-and-failover]]), every node reboot pays it.
  The whole exercise is about making it cheap per-pod, not per-release.
- **Ignoring tokenizer warm.** Rust-based tokenizers (`tokenizers` crate)
  initialize their regex automaton on first use; the first request on a
  cold pod can measure 100+ ms longer than steady state. Include a short
  prompt in the warm-up set.

## 6. References

- Kubernetes. *Pod Priority and Preemption.*
  https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/
  — reference for the `PriorityClass` pattern used by the overprovision
  pool.
- Kubernetes. *Configure Liveness, Readiness, and Startup Probes.*
  https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/
  — authoritative reference for the probe semantics in §2.2.
- Cluster Autoscaler FAQ. *How can I configure overprovisioning with
  Cluster Autoscaler?* https://github.com/kubernetes/autoscaler/blob/master/cluster-autoscaler/FAQ.md
  — the canonical write-up of the pause-pod overprovisioning pattern.
- Karpenter. *Concepts.* https://karpenter.sh/docs/concepts/ — the
  provisioning loop referenced in §2.3.
- vLLM. *Engine configuration — graph capture, worker start-up.*
  https://docs.vllm.ai/ — reference for CUDA graph capture (phase 6) and
  startup semantics relevant to warm-up.
- NVIDIA. *CUDA Graphs.*
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs
  — background on why graph capture is a per-shape cost.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — not directly invoked; model-availability concerns are indirectly
  supported by this exercise's work on responsive scale.
- [mitre-atlas](https://atlas.mitre.org/) — ATLAS techniques around
  resource exhaustion and denial-of-service are mitigated by sensible
  cold-start and warm-pool policy.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline; the "Manage" function covers reliable scale and
  recovery, which is the subject of this exercise.
