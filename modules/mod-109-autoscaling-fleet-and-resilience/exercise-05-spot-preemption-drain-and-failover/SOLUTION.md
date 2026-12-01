# Solution — Exercise 05: Spot Preemption, Drain, and Failover

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-05-spot-preemption-drain-and-failover.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-05-spot-preemption-drain-and-failover.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: implementation / resilience

## 1. Solution overview

Spot (preemptible, Spot VM, Spot Instance — the vocabulary differs per
cloud but the semantics are the same) GPU capacity is roughly 50–80 %
cheaper than on-demand, with one big catch: the cloud can take the node
back on short notice. The learner designs and demonstrates the graceful
degradation path:

1. **Detect** the preemption notice (cloud-specific interrupt webhook or
   metadata signal; Kubernetes-level `NoExecute` taint on the node).
2. **Drain** in-flight requests from the pods on that node without
   accepting new ones.
3. **Fail over** any still-pending work to a surviving replica — ideally
   on an on-demand node that the fleet treats as "the lifeboat".
4. **Reclaim** the node cleanly so the cloud takes it back and a new
   spot node is requested if the fleet is still under-provisioned.

The four artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Preemption-signal plumbing | DaemonSet / Operator config | A cloud-native signal (or the Node Termination Handler) reliably taints or cordons the doomed node ≥ 30 s before shutdown |
| B — Graceful pod drain | `preStop` + probe config + `terminationGracePeriodSeconds` | On SIGTERM, the pod stops accepting new requests, finishes in-flight ones, and exits before the grace period expires |
| C — PDB + fleet policy | `PodDisruptionBudget`, spot-vs-on-demand split | Fleet maintains ≥ N on-demand replicas; voluntary disruption cannot push under that floor |
| D — Chaos drill | Script + log | A simulated preemption (`kubectl drain`, or NTH-triggered taint) does not break SLO; in-flight requests complete or receive deterministic failover, not 500s |

The whole exercise is a test: did the system *degrade* under preemption,
or did it *fail* under it? The two look similar for a few seconds. Only
one of them keeps the error budget intact.

### Spot's two timers

Every spot implementation gives the workload a termination notice that
specifies how long until the hardware is reclaimed. The window varies:

- **AWS EC2 Spot** — 2-minute notice via the EC2 metadata service
  (`/latest/meta-data/spot/instance-action`). See [AWS Spot instance
  interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html).
- **GCP Spot / preemptible VMs** — ≥ 30-second (preemptible) or on-the-fly
  signalling via ACPI / shutdown script. See [GCP Spot VM documentation](https://cloud.google.com/compute/docs/instances/spot).
- **Azure Spot VMs** — 30-second notice via Scheduled Events. See
  [Azure Spot Virtual Machines](https://learn.microsoft.com/azure/virtual-machines/spot-vms).

The learner's design must fit the *shortest* window of the clouds it
targets. Treat 30 seconds as the budget unless explicitly scoped to AWS
with its 2-minute window.

### What "graceful" means here

- **No new requests enter the pod** after the drain signal (readiness
  probe fails).
- **In-flight requests complete** up to a deadline strictly less than the
  termination window.
- **Requests that cannot complete** receive a deterministic response
  (idempotent 503 with `Retry-After`, or a sentinel that the gateway
  retries on a surviving replica) — not a connection reset.
- **The pod exits with exit code 0** before the cloud forcibly kills it.

If the engine does not support request draining natively (most inference
engines do), the drain hook is wrapped in a thin shim that calls an
engine-specific `/pause` endpoint before sleeping.

## 2. Implementation — worked walkthrough

### 2.1 Preemption-signal plumbing (artefact A)

Three plumbing options exist; pick one.

#### Option 1: AWS Node Termination Handler (NTH)

The upstream [AWS Node Termination Handler](https://github.com/aws/aws-node-termination-handler)
runs as a DaemonSet, watches the EC2 metadata service, and on receipt of
a termination notice cordons the node and begins a drain. Install:

```bash
helm upgrade --install aws-node-termination-handler \
  oci://public.ecr.aws/aws-ec2/helm/aws-node-termination-handler \
  --version <pinned> \
  --namespace kube-system \
  --set enableSpotInterruptionDraining=true \
  --set enableRebalanceMonitoring=true \
  --set deleteLocalData=true \
  --set ignoreDaemonSets=true
```

When NTH observes a notice, it:

1. Cordons the node (`kubectl cordon`).
2. Drains the node (`kubectl drain`), honoring PodDisruptionBudgets.
3. Emits a Kubernetes event `SpotInterrupted`.

#### Option 2: Cloud-native equivalent

- **GKE** uses the built-in [node auto-repair + graceful shutdown](https://cloud.google.com/kubernetes-engine/docs/how-to/node-shutdown)
  signal.
- **AKS** uses [Scheduled Events](https://learn.microsoft.com/azure/virtual-machines/windows/scheduled-events)
  with a user-provided handler.

#### Option 3: Karpenter (AWS, GCP, Azure)

[Karpenter](https://karpenter.sh/docs/concepts/) watches spot interrupts
natively on supported clouds and emits the same cordon-and-drain flow
without a separate DaemonSet.

All three plumb into the same Kubernetes taint-and-drain primitives; the
pod-level behavior below is identical for all.

### 2.2 Graceful pod drain (artefact B)

The pod spec encodes the drain in four controls:

```yaml
# inference-deployment.yaml (relevant excerpts)
spec:
  template:
    spec:
      terminationGracePeriodSeconds: 90   # < spot window; see §1 timers
      containers:
        - name: engine
          image: inference/vllm:<pinned>
          lifecycle:
            preStop:
              exec:
                command:
                  - /bin/sh
                  - -c
                  - |
                    # 1. Signal the engine to stop accepting new work.
                    curl -fsS -X POST http://127.0.0.1:8000/admin/drain \
                      -H "Content-Type: application/json" \
                      -d '{"deadline_seconds": 60}' || true

                    # 2. Give in-flight work time to finish.
                    #    Keep this under terminationGracePeriodSeconds.
                    sleep 60

                    # 3. Flush metrics so Prometheus sees the final values.
                    curl -fsS -X POST http://127.0.0.1:8000/admin/flush-metrics || true
          readinessProbe:
            httpGet:
              path: /readyz
              port: 8000
            periodSeconds: 3
            failureThreshold: 1
```

The sequence when Kubernetes decides to terminate the pod:

1. Kubernetes marks the pod for deletion and simultaneously:
   - **Begins the `preStop` hook** (§2.2 excerpt above).
   - **Removes the pod from `Endpoints`** so the Service stops sending it
     new traffic.
   - **Starts the termination-grace-period countdown**.
2. The `preStop` hook POSTs `/admin/drain`. The engine marks itself
   un-ready (its `/readyz` returns 503). The kubelet picks this up on
   the next probe tick and the Service's Endpoints updates again.
3. The engine finishes its remaining in-flight decode loops.
4. The hook sleeps the remaining drain budget (60 s in the example).
5. The hook returns. Kubernetes sends SIGTERM to PID 1 inside the
   container; the engine's SIGTERM handler closes the server and exits.
6. If the grace period expires before exit, SIGKILL fires. Design for
   the grace period as the ceiling, not a floor.

**What `/admin/drain` must do inside the engine.** If using vLLM, the
engine exposes a graceful-shutdown signal via its runtime; implementations
differ per release. The portable approach is a tiny FastAPI sidecar in
the same container that flips a flag, serves `/readyz` from that flag,
and proxies POST `/v1/completions` to the engine only while the flag is
healthy. On drain, flip the flag and let in-flight completions finish.

### 2.3 PDB and fleet policy (artefact C)

Spot-only fleets evaporate under a region-wide reclaim. The policy keeps
a floor of on-demand capacity.

```yaml
# pdb.yaml
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: vllm-inference
  namespace: serve
spec:
  minAvailable: 2       # never drop below 2 replicas via voluntary disruption
  selector:
    matchLabels:
      app: vllm-inference
```

Combined with node-pool policy:

- **On-demand node pool**: `minSize` ≥ 2, labeled
  `node.kubernetes.io/lifecycle=on-demand`, un-tainted.
- **Spot node pool**: autoscaled from the HPA + Cluster Autoscaler,
  labeled `node.kubernetes.io/lifecycle=spot`, tainted
  `node.kubernetes.io/lifecycle=spot:NoSchedule`, with the inference
  Deployment tolerating that taint.

Pod anti-affinity + topology spread encourage the PDB's floor to live on
on-demand nodes:

```yaml
spec:
  template:
    spec:
      topologySpreadConstraints:
        - maxSkew: 1
          topologyKey: node.kubernetes.io/lifecycle
          whenUnsatisfiable: ScheduleAnyway
          labelSelector:
            matchLabels:
              app: vllm-inference
      tolerations:
        - key: node.kubernetes.io/lifecycle
          operator: Equal
          value: spot
          effect: NoSchedule
```

Separately, a smaller "lifeboat" `Deployment` can be scheduled onto
on-demand only (no toleration for the spot taint). When spot preemption
is massive, the gateway sheds traffic to the lifeboat.

### 2.4 Chaos drill (artefact D)

Trigger a drain and observe the effect on the fleet.

Option 1: Kubernetes-native drain (no cloud event):

```bash
# Pick one of the GPU nodes serving the deployment.
NODE=$(kubectl get pods -n serve -l app=vllm-inference -o jsonpath='{.items[0].spec.nodeName}')

# Drain it. --disable-eviction=false respects the PDB.
kubectl drain "$NODE" \
  --delete-emptydir-data \
  --ignore-daemonsets \
  --grace-period=90 \
  --timeout=180s
```

Option 2: NTH simulation mode:

```bash
kubectl annotate node "$NODE" aws-node-termination-handler/action-id=SPOT_INTERRUPTION --overwrite
# NTH's test hook will cordon+drain the node.
```

While the drain runs, keep a modest load generator (from
[[exercise-02-hpa-on-queue-depth-and-ttft-p99]]) streaming requests.
Measure:

- **Request success rate** — should stay at ≥ 99.9 % throughout; any 5xx
  observed must be `503` with `Retry-After`, not a connection reset.
- **TTFT P99** — can rise briefly during drain but must return under SLO
  within the normal scale-up cadence.
- **Replica count** — the HPA (or the Cluster Autoscaler) notices the
  drained node and schedules replacement capacity. The on-demand floor
  from the PDB holds steady.
- **Pod exit codes** — all terminating pods exit 0 within
  `terminationGracePeriodSeconds`. No SIGKILL survivors.

Capture `kubectl get events -n serve --sort-by=.lastTimestamp` across the
drill. Expected events:

```
Normal   Draining        node/<spot-node>     Marking node for drain
Normal   Preempted       pod/vllm-...         Pod drained; in-flight requests completed
Warning  FailedScheduling pod/vllm-...        0/N nodes available ... (brief, during replacement)
Normal   Scheduled       pod/vllm-...         Successfully assigned to <new-node>
Normal   SpotInterrupted node/<spot-node>     Node cordoned due to spot interruption
```

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Preemption signal present.** Either NTH / Karpenter / cloud-native
   handler is deployed; a test annotation triggers cordon + drain in the
   lab.
2. **Grace period < spot window.** `terminationGracePeriodSeconds` is less
   than the cloud's advertised termination notice for the fleet's
   shortest cloud (AWS 2 min, GCP / Azure 30 s).
3. **Drain hook stops new traffic first.** On SIGTERM, the pod's readiness
   probe fails immediately; the Service's Endpoints list drops it; new
   requests do not arrive.
4. **In-flight requests complete.** A load generator run during drain
   shows no connection resets; any 5xx are structured 503s with
   `Retry-After`.
5. **PDB respected.** `kubectl drain` surfaces the PDB block when it
   would push the deployment under `minAvailable`; the drill proves this
   by trying to drain multiple nodes at once.
6. **On-demand floor preserved.** After the drill, at least `minAvailable`
   replicas run on nodes labelled on-demand.
7. **Replacement provisioned.** New pod(s) land on a replacement node
   within the HPA + Cluster Autoscaler cadence; TTFT returns under SLO.
8. **Clean exit codes.** All drained pods logged exit 0; no SIGKILL
   logged.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 12 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Preemption signal plumbing deployed and tested with a simulated interrupt | 2 |
| 2 | Grace period sized against the target cloud's notice window, with headroom | 2 |
| 3 | `preStop` hook stops new traffic before sleeping; readiness probe flips un-ready | 2 |
| 4 | Engine completes in-flight requests; no connection resets in the drill | 2 |
| 5 | PDB with explicit `minAvailable` floor, tested against double-drain | 2 |
| 6 | Spot vs. on-demand split with taints, tolerations, and topology spread | 2 |
| 7 | Chaos drill log shows events, metrics, and exit codes consistent with graceful drain | 2 |
| 8 | Failover path documented (sentinel error, retry-after, lifeboat deployment) | 2 |

## 5. Common mistakes

- **`terminationGracePeriodSeconds` = 30 on AWS, 120 on GCP.** Reverse of
  the reality; GCP's window is tighter. Set the grace to the smaller
  window across all clouds you deploy to.
- **No drain hook; just SIGTERM.** Many inference engines do not shut
  down gracefully on SIGTERM — they close the HTTP listener immediately
  and drop in-flight requests. A `preStop` hook that calls an admin
  drain endpoint is the fix.
- **`preStop sleep 30` without disabling readiness.** The pod is still in
  `Endpoints` for the first 1–2 seconds; new requests hit it, race the
  shutdown, and fail. Flip readiness un-ready first, then sleep.
- **PDB on the wrong selector.** A PDB that selects `app=vllm-inference`
  but the deployment uses `app.kubernetes.io/name=vllm` protects nothing.
  Verify selector match with `kubectl describe pdb`.
- **Eviction count in PDB higher than the on-demand floor.** If
  `minAvailable: 2` but the on-demand pool has only 1 replica, the PDB
  will block even voluntary drains and the cluster autoscaler cannot
  rebalance. Size the floor correctly.
- **No lifeboat path.** When spot *is* reclaimed en masse (regional
  event), the HPA cannot bring up replacement capacity because the spot
  pool is empty. The gateway must have a route to an on-demand-only
  deployment, or (with [[exercise-06-multi-region-provider-fallback-router]])
  a different region.
- **Draining from the pod side without cordoning.** The pod exits, the
  Deployment immediately creates a replacement on the **same** node,
  which is about to disappear. Cordon the node (NTH does this; raw
  `kubectl delete pod` does not).
- **Treating "retry-after" as hope.** The gateway must *actually* retry
  on a sibling replica, with a bounded retry count and idempotency keys
  on write requests. A `Retry-After: 5` with no retry policy on the
  client is just a slow 503.
- **Measuring drain success by pod exit code alone.** Exit code 0 means
  the kubelet did not SIGKILL; it does not mean every in-flight request
  completed. Measure at the client — success rate over the drill window
  is the metric that matters.

## 6. References

- Kubernetes. *Pod Lifecycle — Termination.*
  https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#pod-termination
  — the authoritative reference for `terminationGracePeriodSeconds`,
  `preStop`, SIGTERM ordering, and Endpoints update timing.
- Kubernetes. *Specifying a Disruption Budget.*
  https://kubernetes.io/docs/tasks/run-application/configure-pdb/ —
  reference for PDB semantics and voluntary-disruption behavior.
- Kubernetes. *Safely Drain a Node.*
  https://kubernetes.io/docs/tasks/administer-cluster/safely-drain-node/
  — reference for `kubectl drain` and its interaction with PDBs.
- AWS. *Spot Instance interruption notices.*
  https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-interruptions.html
  — the 2-minute notice contract referenced in §1.
- GCP. *Spot VMs.* https://cloud.google.com/compute/docs/instances/spot —
  the ≥ 30-second notice contract referenced in §1.
- Azure. *Spot Virtual Machines.*
  https://learn.microsoft.com/azure/virtual-machines/spot-vms — the
  30-second notice contract referenced in §1.
- AWS. *AWS Node Termination Handler.*
  https://github.com/aws/aws-node-termination-handler — the DaemonSet
  used in §2.1 option 1.
- Karpenter. *Spot interrupt handling.*
  https://karpenter.sh/docs/concepts/ — the native interrupt flow.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — not directly invoked; availability under hardware reclaim is
  governance concern, not an ML-specific control.
- [mitre-atlas](https://atlas.mitre.org/) — ATLAS techniques around
  denial of service are indirectly mitigated by resilience engineering.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline; the "Manage" function covers reliable operation
  under adverse infrastructure events.
