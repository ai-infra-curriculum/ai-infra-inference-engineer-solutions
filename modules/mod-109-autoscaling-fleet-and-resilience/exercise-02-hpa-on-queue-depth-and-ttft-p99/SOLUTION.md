# Solution — Exercise 02: HPA on Queue Depth and TTFT P99

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-02-hpa-on-queue-depth-and-ttft-p99.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-02-hpa-on-queue-depth-and-ttft-p99.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: implementation / autoscaling

## 1. Solution overview

The learner wires a **Horizontal Pod Autoscaler (HPA)** for an inference
`Deployment` that scales on two custom signals from the engine, not on CPU:

1. **Queue depth** — the number of requests waiting to be admitted
   (`vllm:num_requests_waiting` on vLLM, or the equivalent counter on
   another engine). This is the **primary** scaling signal because it is a
   leading indicator: queue grows before latency.
2. **TTFT P99** — the time-to-first-token 99th percentile over a short
   window. This is the **guardrail** signal: it catches cases where queue
   depth is low but each prefill is heavy enough to blow the SLO.

The three artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Custom-metrics bridge | Prometheus Adapter config *or* KEDA `ScaledObject` | Prometheus series surfaces through the Kubernetes custom-metrics API; `kubectl get --raw` resolves each query |
| B — HPA manifest | `HorizontalPodAutoscaler` YAML | Two `External` or `Pods` metrics with thresholds, `behavior` block tuned for inference (slow scale-down, fast scale-up) |
| C — Load-driven validation | Script + plot or table | Load generator drives queue depth above threshold; replica count rises within the stabilization window; TTFT P99 returns below SLO |

Pin the Prometheus Adapter chart (or the KEDA operator) and the Kubernetes
API version used by the HPA (`autoscaling/v2`). Custom-metrics plumbing
changed across Kubernetes 1.21 → 1.26; verify the chosen path against the
pinned cluster version.

### Why not CPU-based autoscaling

CPU utilization is a **lagging** signal for inference. Decode is memory-
bandwidth-bound, not CPU-bound; a saturated engine can show modest CPU
while GPU is at 95 % and the queue is unbounded. Worse, when CPU does
spike, the queue is already long and replicas lagging behind by one HPA
tick (default 15 s) means TTFT P99 has already blown. The signals in §1
that matter are inside the engine.

Three alternatives were considered and ruled out:

- **`DCGM_FI_DEV_GPU_UTIL`** (SM active fraction). Rules out false negatives
  from CPU, but conflates "active" with "saturated" — a kernel occupying one
  SM reads 100 %. Good for cost dashboards; too noisy for HPA.
- **`DCGM_FI_PROF_DRAM_ACTIVE`** (HBM bandwidth fraction). Honest capacity
  signal for decode-heavy workloads but lags queue depth and is noisy below
  saturation.
- **Request rate alone.** Ignores prompt length. A sudden burst of 128 k
  prompts spikes TTFT without changing request rate; HPA would miss it.

Queue depth + TTFT P99 captures both the "we have too many requests" case
(queue) and the "we have the wrong *kind* of requests" case (TTFT).

### The two-metrics contract

The HPA's utilization math is the same for both metrics:

```
desiredReplicas = ceil(currentReplicas × currentValue / targetValue)
```

With two metrics, Kubernetes evaluates each independently and picks the
**larger** desired-replica count. So:

- Primary **queue depth per replica** target: a utilization-style metric
  with a low threshold (e.g. 5–8 waiting requests per replica). Scales up
  the moment the engine starts queueing.
- Guardrail **TTFT P99** target: an absolute target in milliseconds (e.g.
  1500 ms) that kicks in when queue depth is misleading — long prefills,
  GPU-level contention, or warm-pool cold slots.

If either violates its target, replicas grow. Both must be comfortably
under target before the HPA considers scale-down.

## 2. Implementation — worked walkthrough

### 2.1 Custom-metrics bridge (artefact A)

There are two production-grade paths. Pick one — do not run both. Both
plug into the same `autoscaling/v2` HPA API.

#### Path 1: Prometheus Adapter

Prometheus Adapter exposes PromQL queries as Kubernetes custom metrics via
the `custom.metrics.k8s.io` and `external.metrics.k8s.io` APIs.

```yaml
# prom-adapter-values.yaml
prometheus:
  url: http://prometheus-operated.monitoring.svc
  port: 9090

rules:
  # Queue depth per pod: "Pods" metric — automatically divided by replica
  # count by the HPA when `AverageValue` isn't set.
  custom:
    - seriesQuery: 'vllm:num_requests_waiting{namespace!="",pod!=""}'
      resources:
        overrides:
          namespace: {resource: "namespace"}
          pod: {resource: "pod"}
      name:
        matches: "^vllm:num_requests_waiting$"
        as: "vllm_queue_waiting"
      metricsQuery: 'avg_over_time(<<.Series>>{<<.LabelMatchers>>}[1m])'

  # TTFT P99 across all pods of the deployment: "External" metric — a
  # single scalar scoped by labels, not per-pod.
  external:
    - seriesQuery: 'histogram_quantile(0.99, sum by (le, deployment) (rate(vllm:time_to_first_token_seconds_bucket[2m])))'
      resources:
        overrides:
          deployment: {resource: "deployment"}
      name:
        as: "vllm_ttft_p99_seconds"
      metricsQuery: 'histogram_quantile(0.99, sum by (le, deployment) (rate(vllm:time_to_first_token_seconds_bucket{<<.LabelMatchers>>}[2m])))'
```

Install:

```bash
helm upgrade --install prom-adapter prometheus-community/prometheus-adapter \
  --version <pinned> \
  --namespace monitoring \
  --values prom-adapter-values.yaml
```

Verify the metrics reach the API server:

```bash
# Queue depth, per pod
kubectl get --raw \
  "/apis/custom.metrics.k8s.io/v1beta1/namespaces/serve/pods/*/vllm_queue_waiting" \
  | jq .

# TTFT P99 as external metric
kubectl get --raw \
  "/apis/external.metrics.k8s.io/v1beta1/namespaces/serve/vllm_ttft_p99_seconds" \
  | jq .
```

Both should return a non-empty `items` array when the engine is serving.

#### Path 2: KEDA

KEDA replaces the Prometheus Adapter layer with a `ScaledObject` that
drives an auto-generated HPA. Simpler if you don't already run Prometheus
Adapter, more opinionated about scaling semantics.

```yaml
# scaledobject.yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-inference
  namespace: serve
spec:
  scaleTargetRef:
    name: vllm-inference         # Deployment name
  minReplicaCount: 2
  maxReplicaCount: 20
  pollingInterval: 15
  cooldownPeriod: 300
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 30
          policies:
            - type: Percent
              value: 100
              periodSeconds: 30
        scaleDown:
          stabilizationWindowSeconds: 600   # slow decay — see §5
          policies:
            - type: Percent
              value: 25
              periodSeconds: 60
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_queue_waiting_per_replica
        threshold: "5"
        query: |
          sum(vllm:num_requests_waiting{namespace="serve",
                                        deployment="vllm-inference"})
          /
          max(kube_deployment_status_replicas{namespace="serve",
                                              deployment="vllm-inference"})
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_ttft_p99_ms
        threshold: "1500"
        query: |
          1000 * histogram_quantile(0.99,
            sum by (le) (rate(vllm:time_to_first_token_seconds_bucket{
              namespace="serve", deployment="vllm-inference"}[2m])))
```

Either path yields the same HPA contract at the `autoscaling/v2` level.
The rest of this solution shows the Prometheus-Adapter form; KEDA users
read it as "the HPA KEDA generated for you".

### 2.2 HPA manifest (artefact B)

```yaml
# hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: vllm-inference
  namespace: serve
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-inference
  minReplicas: 2
  maxReplicas: 20

  metrics:
    # Primary: queue depth per pod. "AverageValue" means the HPA computes
    # desired replicas such that the per-pod mean equals targetValue.
    - type: Pods
      pods:
        metric:
          name: vllm_queue_waiting
        target:
          type: AverageValue
          averageValue: "5"     # waiting requests per replica

    # Guardrail: TTFT P99 across the deployment, as an external scalar.
    - type: External
      external:
        metric:
          name: vllm_ttft_p99_seconds
          selector:
            matchLabels:
              deployment: vllm-inference
        target:
          type: Value
          value: "1.5"          # seconds; alarm when deployment-wide P99 breaches

  behavior:
    scaleUp:
      stabilizationWindowSeconds: 30
      selectPolicy: Max
      policies:
        - type: Percent
          value: 100
          periodSeconds: 30
        - type: Pods
          value: 4
          periodSeconds: 30
    scaleDown:
      stabilizationWindowSeconds: 600   # 10 minutes, slow — see §5
      selectPolicy: Min
      policies:
        - type: Percent
          value: 25
          periodSeconds: 60
        - type: Pods
          value: 1
          periodSeconds: 60
```

Three deliberate choices:

- **`stabilizationWindowSeconds: 30` for scale-up, `600` for scale-down.**
  Cold-start of a GPU pod is slow (image pull, driver init, weight load,
  CUDA graph capture — see [[cold-start-and-warm-pool-strategy]]). Scale-up
  must react in the ~30 s band to match HPA tick cadence. Scale-down is
  intentionally patient — scaling a pod back in has the same cold-start
  cost; collapsing on a dip only to re-pay the cost on the next peak is a
  textbook scale-flap.
- **Scale-up step limits**: both "double the replica count" and "add 4 pods"
  per 30 s, whichever is larger. Stops a runaway queue from requesting
  40 replicas in one tick.
- **Scale-down step limit**: at most 25 % or 1 pod per minute, whichever is
  smaller. Keeps the collapse gentle.

### 2.3 Load-driven validation (artefact C)

Validate with a closed-loop load generator that ramps concurrency until
the HPA fires. The same minimal generator from
[[prom-grafana-otel-inference-stack-base]] works, driven from a Python
script:

```python
# ramp_load.py — single file, no deps beyond httpx
import argparse, asyncio, time
import httpx

async def one(client, url, body):
    t0 = time.perf_counter()
    r = await client.post(url, json=body, timeout=180)
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000.0

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--start", type=int, default=8)
    p.add_argument("--stop", type=int, default=128)
    p.add_argument("--step", type=int, default=16)
    p.add_argument("--hold-seconds", type=int, default=120)
    args = p.parse_args()

    prompt = "The HPA ramp test reads: " + "token " * 256
    body = {"model": args.model, "prompt": prompt, "max_tokens": 128, "temperature": 0.0}

    async with httpx.AsyncClient() as client:
        for c in range(args.start, args.stop + 1, args.step):
            sem = asyncio.Semaphore(c)
            async def guarded():
                async with sem:
                    return await one(client, args.url, body)
            print(f"[{time.strftime('%H:%M:%S')}] concurrency={c}")
            deadline = time.perf_counter() + args.hold_seconds
            tasks = []
            while time.perf_counter() < deadline:
                tasks.append(asyncio.create_task(guarded()))
                await asyncio.sleep(0.05)
            await asyncio.gather(*tasks, return_exceptions=True)

asyncio.run(main())
```

Run with `python ramp_load.py --url http://svc:8000/v1/completions --model
...`. In a second shell, watch the HPA react:

```bash
kubectl get hpa vllm-inference -w
kubectl get pods -l app=vllm-inference -w
```

Expected pattern (actual numbers are workload-dependent):

```
NAME            REFERENCE                   TARGETS                           MINPODS   MAXPODS   REPLICAS
vllm-inference  Deployment/vllm-inference   2/5 (avg), 0.8/1.5                2         20        2
vllm-inference  Deployment/vllm-inference   9/5 (avg), 1.1/1.5                2         20        2   ← breach
vllm-inference  Deployment/vllm-inference   9/5 (avg), 1.3/1.5                2         20        4   ← scale-up
vllm-inference  Deployment/vllm-inference   6/5 (avg), 1.4/1.5                2         20        4
vllm-inference  Deployment/vllm-inference   5/5 (avg), 1.2/1.5                2         20        4
```

Plot three lines over time: `vllm:num_requests_waiting` (sum),
`vllm_ttft_p99_ms`, and `kube_deployment_status_replicas`. A passing
submission shows queue depth spiking, replica count climbing within ~30 s,
and both metrics settling below target once new replicas are warm.

If TTFT keeps climbing while queue depth flattens, the new replicas are
still **cold** — they are `Ready` to the HPA but have not finished CUDA
graph capture. That is exactly the gap that
[[cold-start-and-warm-pool-strategy]] (exercise 04) closes.

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Metrics-API plumbing.** `kubectl get --raw` returns both
   `vllm_queue_waiting` (per-pod) and `vllm_ttft_p99_seconds` (external)
   with current values. No "metric unknown" errors.
2. **HPA apiVersion.** `autoscaling/v2`; not `v1`, not `v2beta2`.
3. **Two metrics wired.** The HPA spec includes both the primary queue
   signal (`Pods`/`AverageValue`) and the guardrail TTFT signal
   (`External`/`Value`). The thresholds are documented against the SLO.
4. **Behavior block present.** Scale-up stabilization ≤ 60 s; scale-down
   stabilization ≥ 300 s. Per-tick step limits (percent + absolute) on both
   directions.
5. **Load-driven proof.** A load generator demonstrably drives queue depth
   above the threshold; replica count rises; metrics return under target
   before the run ends. Plot or table included.
6. **No CPU metric.** The HPA does **not** list a CPU resource metric —
   see §5 for why.
7. **Idempotent.** `kubectl apply -f hpa.yaml` on an unchanged file produces
   no replica churn.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 10 / 14.

| # | Item | Points |
|---|---|---|
| 1 | Custom-metrics bridge (Prometheus Adapter or KEDA) is configured and reachable via the Kubernetes metrics API | 2 |
| 2 | HPA uses `autoscaling/v2` and names both queue depth (primary) and TTFT P99 (guardrail) | 2 |
| 3 | Thresholds justified against an explicit SLO; TTFT threshold matches the workload's SLO budget | 2 |
| 4 | `behavior` block tuned asymmetrically (fast up, slow down) with per-tick step limits | 2 |
| 5 | Load-driven validation shows the HPA firing within the stabilization window and settling below target | 2 |
| 6 | Dashboards or screenshots capture queue depth, TTFT P99, and replica count over the same time window | 2 |
| 7 | Discussion of why CPU-based autoscaling was ruled out is explicit, not implied | 2 |

## 5. Common mistakes

- **Letting CPU utilization into the HPA "just in case".** With two metrics,
  Kubernetes takes the max desired count. A CPU metric that reacts late and
  overshoots still forces a scale event — now the HPA is driven by whichever
  metric is loudest, not the one that reflects SLO. Leave CPU out.
- **Setting scale-down as aggressive as scale-up.** A 60 s scale-down
  stabilization window on an inference HPA produces **scale flap**:
  burst arrives, pods scale up, burst clears, pods scale down, burst
  returns, cold-start cost paid again. Make scale-down ≥ 5× scale-up.
- **Measuring TTFT P99 over a 5 s window.** The histogram has too few
  samples at low QPS; the quantile is noise and the HPA chases phantoms.
  Window the TTFT PromQL at ≥ 60 s with a 2 min `rate()` and accept the
  smoothing.
- **Threshold set to "an SLO-looking number" without evidence.** If the SLO
  is 2000 ms, the HPA threshold should be *lower* (say 1500 ms) so the
  system scales **before** the SLO is breached, not in response to the
  breach. Build in slack.
- **Scaling the wrong resource.** HPA scales pods; it does not add GPUs.
  Pair the HPA with a Cluster Autoscaler or Karpenter config whose node
  pool has GPU instances. Scaling pods when no new node can come up means
  pods sit `Pending` and the queue backs up anyway. See [[spot-preemption-drain-and-failover]].
- **Not accounting for cold-start.** A newly-scheduled pod is `Ready` long
  before the engine is warm. If the readiness probe fires after the HTTP
  port opens but before CUDA graph capture, the HPA counts the pod as
  "serving" and sees replicas rising while TTFT P99 keeps climbing. Gate
  readiness on the engine's own warm-up signal (vLLM emits a line on
  engine ready; use that as a `readinessProbe` target).
- **Prometheus Adapter rules that match the wrong series.** If the adapter
  rule matches `vllm:num_requests_waiting` without namespace / pod
  scoping, the metric collapses into a single value and the HPA's
  `AverageValue` math divides by nothing useful. Verify that
  `custom.metrics.k8s.io/.../pods/*/...` returns one item per pod.
- **KEDA cooldown confused with HPA stabilization.** KEDA's `cooldownPeriod`
  controls the delay before the deployment can scale to **zero**; it is not
  a replacement for `scaleDown.stabilizationWindowSeconds`. Set both; the
  cooldown applies at the zero boundary only.

## 6. References

- Kubernetes. *Horizontal Pod Autoscaling.*
  https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
  — canonical reference for `autoscaling/v2`, `behavior` semantics, and
  the metrics resolution contract.
- Kubernetes. *HPA Walkthrough — Custom Metrics.*
  https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale-walkthrough/
  — worked example of using `Pods` and `External` metrics.
- Prometheus Adapter. *User guide and rule reference.*
  https://github.com/kubernetes-sigs/prometheus-adapter — rule syntax used
  in artefact A, path 1.
- KEDA. *Prometheus scaler.*
  https://keda.sh/docs/latest/scalers/prometheus/ — reference for the
  trigger spec used in artefact A, path 2.
- vLLM. *Production metrics.* https://docs.vllm.ai/en/latest/serving/metrics.html
  — `vllm:num_requests_waiting`, `vllm:time_to_first_token_seconds` series
  definitions. Verify field names against the pinned vLLM release.
- Kubernetes blog. *Configurable scale velocity for HPA.*
  https://kubernetes.io/blog/2020/05/26/scale-velocity/ — background on the
  asymmetric `behavior` block.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — not directly invoked; ML-availability concerns in ML2 (data poisoning
  of fed metrics) are out of scope for this exercise.
- [mitre-atlas](https://atlas.mitre.org/) — resource-exhaustion techniques
  are mitigated in part by sensible scale-up policies; this HPA is a
  control, not an exploit target.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline; this exercise supports the "Manage" function by
  defining measurable, auditable autoscaling policy.
