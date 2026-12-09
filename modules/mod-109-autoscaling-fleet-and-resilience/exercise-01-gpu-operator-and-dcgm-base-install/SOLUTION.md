# Solution — Exercise 01: GPU Operator and DCGM Base Install

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-01-gpu-operator-and-dcgm-base-install.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-01-gpu-operator-and-dcgm-base-install.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: implementation / infrastructure

## 1. Solution overview

The learner installs the **NVIDIA GPU Operator** on a Kubernetes cluster and
proves that a running GPU workload shows up as **DCGM** metrics in Prometheus.
Every other exercise in this module assumes this floor: HPA (ex 02) needs
custom GPU and engine metrics, MIG/MPS (ex 03) needs the Operator's MIG
Manager, cold-start (ex 04) needs node-level readiness signals, spot drain
(ex 05) needs a DCGM-backed health check, and the multi-region router (ex 06)
reads cross-region latency via the same Prometheus substrate.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Preflight checklist | Markdown table | Kernel, container runtime, taints, cluster version documented against the pinned Operator release's support matrix |
| B — Helm install manifest | `values.yaml` + command | Operator comes up clean on pinned version; driver, toolkit, device plugin, DCGM-exporter all `Running` |
| C — GPU smoke-test pod | `Pod` YAML + log | `nvidia-smi` runs in the pod; reports the expected GPU model and driver version |
| D — DCGM-exporter scrape | ServiceMonitor or scrape config | Prometheus scrapes `dcgm-exporter` on each GPU node; `DCGM_FI_DEV_GPU_UTIL` appears |
| E — Readiness signal | Query + screenshot | `DCGM_FI_DEV_XID_ERRORS` is 0, `DCGM_FI_DEV_FB_USED` tracks a known workload |

Pin the GPU Operator chart version, the driver version, and the DCGM-exporter
image tag explicitly. Component versions move in lockstep with Kubernetes and
driver support windows; verify every version against NVIDIA's platform support
matrix for the pinned Operator release before copying.

### Why the GPU Operator exists at all

Running GPU workloads on Kubernetes without the Operator means hand-managing
**five** things on every node: a matching kernel driver, the NVIDIA container
toolkit, the Kubernetes device plugin, DCGM for telemetry, and (if sharing
GPUs) the MIG manager or time-slicing configuration. Each has its own upgrade
cadence and its own kernel / runtime compatibility matrix.

The [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html)
packages all of these as Kubernetes operands, driven by a single
`ClusterPolicy` CRD. The Operator reconciles the desired state:

- Installs the **driver** as a DaemonSet (container-based) or honours a
  pre-installed host driver.
- Installs the **NVIDIA container toolkit** so the runtime can mount GPU
  devices into containers.
- Installs the **Kubernetes device plugin** that advertises `nvidia.com/gpu`
  resources to the scheduler.
- Installs **DCGM** and **DCGM-exporter** for telemetry.
- Optionally installs the **MIG Manager**, **MPS control daemon**, **node
  feature discovery**, and the **validator** that smoke-tests the stack.

Treat the Operator as the contract that keeps driver / toolkit / plugin in
sync. Upgrading one of them out-of-band is where most GPU-node outages begin.

### What DCGM actually measures

[DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/overview.html)
(Data Center GPU Manager) is NVIDIA's management and telemetry library.
DCGM-exporter translates a subset of DCGM's field IDs into Prometheus
metrics. The ones that matter for an inference fleet:

| DCGM field | Prometheus metric | What it means |
|---|---|---|
| `DCGM_FI_DEV_GPU_UTIL` | SM utilization percentage | Fraction of time at least one kernel was active; **not** the same as "throughput" |
| `DCGM_FI_DEV_MEM_COPY_UTIL` | Memory-controller utilization | Fraction of time the HBM controllers were moving data |
| `DCGM_FI_DEV_FB_USED` / `DCGM_FI_DEV_FB_FREE` | Frame-buffer (HBM) in bytes | How much HBM the workload is holding; sum weights + KV + activations |
| `DCGM_FI_DEV_POWER_USAGE` | Watts | Board-level power draw; proxy for sustained load |
| `DCGM_FI_DEV_GPU_TEMP` | Celsius | Thermal state; thermal throttling is silent in utilization |
| `DCGM_FI_DEV_XID_ERRORS` | Count of XID errors | Driver-reported hardware / ECC / fault events; non-zero is a signal, not a crash |
| `DCGM_FI_PROF_GR_ENGINE_ACTIVE` | Fraction active (profiling field) | SM-level active fraction from the profiling API; more faithful than `GPU_UTIL` |
| `DCGM_FI_PROF_DRAM_ACTIVE` | HBM read/write active fraction | Memory-bandwidth saturation signal; decode workloads live here |

Two caveats from the DCGM docs that trip people up:

- **`DCGM_FI_DEV_GPU_UTIL` is a boolean-over-time**, not a percentage of
  compute. A single thread occupying one SM for the whole sampling window
  reports 100 %. The `DCGM_FI_PROF_*` profiling fields are the ones to trust
  for capacity planning.
- **MIG partitions report as separate GPU instances**. Each MIG slice gets
  its own labels on the exporter output; dashboards must group by `GPU-UUID`
  **and** `GPU-I-ID` on MIG-enabled nodes.

## 2. Implementation — worked walkthrough

### 2.1 Preflight (artefact A)

Before `helm install`, confirm the cluster matches the Operator's support
matrix. Put the following into `preflight.md` and tick each item:

| Check | Command | Expected |
|---|---|---|
| Kubernetes version | `kubectl version --short` | Falls inside the pinned Operator release's supported range (see the Operator platform-support doc) |
| Container runtime | `kubectl get nodes -o wide` | `containerd` or `cri-o` at a version listed as supported |
| Kernel / distro on GPU nodes | `uname -r`, `cat /etc/os-release` | Listed in the Operator's precompiled driver matrix *or* using `driver.repoConfig` |
| Taints on GPU nodes | `kubectl describe node <gpu-node> \| grep Taint` | GPU nodes carry a taint (e.g. `nvidia.com/gpu=present:NoSchedule`) so only tolerating pods land there |
| Pre-existing driver | SSH to GPU node, `nvidia-smi` | Either absent (Operator installs it) or present at exactly the version to be pinned (set `driver.enabled=false`) |
| Namespace reserved | `kubectl create ns gpu-operator` | Operator lands in its own namespace |
| Prometheus running | `kubectl get pods -n monitoring` | kube-prometheus-stack or equivalent is `Running`; `ServiceMonitor` CRD is present |

If any check fails, fix it before install. The Operator will surface a
confusing error otherwise ("CUDA driver version mismatch", "device plugin
Init: no such file or directory") and the fix lives upstream of the chart.

### 2.2 Helm install (artefact B)

```bash
# gpu-operator-install.sh
set -euo pipefail

CHART_VERSION="v24.9.0"             # pin — verify against release notes
DRIVER_VERSION="550.90.07"          # pin — verify in support matrix
TOOLKIT_VERSION="1.16.1"            # pin
DCGM_EXPORTER_TAG="3.3.7-3.5.0"     # pin

helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update

helm upgrade --install gpu-operator nvidia/gpu-operator \
  --version "${CHART_VERSION}" \
  --namespace gpu-operator --create-namespace \
  --values values.yaml
```

```yaml
# values.yaml
driver:
  enabled: true
  version: "550.90.07"            # must match $DRIVER_VERSION
  # Use repoConfig for distros not covered by precompiled images:
  # repoConfig:
  #   configMapName: repo-config
toolkit:
  enabled: true
  version: "v1.16.1-ubuntu20.04"

devicePlugin:
  enabled: true

dcgmExporter:
  enabled: true
  image:
    repository: nvcr.io/nvidia/k8s/dcgm-exporter
    tag: "3.3.7-3.5.0-ubuntu22.04"
  serviceMonitor:
    enabled: true                  # relies on kube-prometheus-stack CRDs
    interval: 15s
    additionalLabels:
      release: kube-prometheus-stack   # match your Prometheus Operator selector

validator:
  plugin:
    enabled: true
  driver:
    enabled: true
  toolkit:
    enabled: true
  cuda:
    enabled: true

# Keep all GPU-Operator components off non-GPU nodes.
nodeSelector:
  nvidia.com/gpu.present: "true"

# Tolerate the GPU taint used by node pools.
tolerations:
  - key: nvidia.com/gpu
    operator: Equal
    value: present
    effect: NoSchedule
```

Expected rollout: every GPU node runs a pod from each of the DaemonSets
below. `kubectl -n gpu-operator get pods -o wide` should settle within a few
minutes:

```
NAME                                      READY   STATUS    NODE
gpu-operator-...                          1/1     Running   <control-plane>
nvidia-driver-daemonset-...               1/1     Running   <gpu-node>
nvidia-container-toolkit-daemonset-...    1/1     Running   <gpu-node>
nvidia-device-plugin-daemonset-...        1/1     Running   <gpu-node>
nvidia-dcgm-exporter-...                  1/1     Running   <gpu-node>
nvidia-operator-validator-...             1/1     Running   <gpu-node>
gpu-feature-discovery-...                 1/1     Running   <gpu-node>
```

If `nvidia-operator-validator` stays `Init:0/N`, the validator is waiting on
a downstream operand — read the `kubectl logs` from the init container that
is not yet ready and fix that one. The validator is intentionally the last
to go `Ready`; do not disable it to "unblock" the install.

### 2.3 GPU smoke-test pod (artefact C)

```yaml
# gpu-smoke.yaml
apiVersion: v1
kind: Pod
metadata:
  name: gpu-smoke
  namespace: default
spec:
  restartPolicy: Never
  tolerations:
    - key: nvidia.com/gpu
      operator: Equal
      value: present
      effect: NoSchedule
  containers:
    - name: smi
      image: nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04
      command: ["bash", "-lc", "nvidia-smi && sleep 60"]
      resources:
        limits:
          nvidia.com/gpu: 1
```

```bash
kubectl apply -f gpu-smoke.yaml
kubectl wait --for=condition=Ready pod/gpu-smoke --timeout=90s
kubectl logs pod/gpu-smoke
kubectl delete pod/gpu-smoke
```

Expected log excerpt (exact fields vary by GPU model and driver):

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 550.90.07   Driver Version: 550.90.07   CUDA Version: 12.4       |
|-------------------------------+----------------------+----------------------+
| GPU  Name        ... | ... Memory-Usage | GPU-Util  Compute M. |
|=======================+======================+======================+
|   0  NVIDIA H100 ...  | 0MiB / 81559MiB  |      0 %      Default |
+-----------------------------------------------------------------------------+
```

Three things to confirm before moving on:

1. The reported driver version matches `driver.version` in `values.yaml`
   exactly. A mismatch means a host driver shadowed the Operator's; set
   `driver.enabled=false` and pin on the host, or uninstall the host driver.
2. Only `nvidia.com/gpu: 1` was requested, yet the pod sees the GPU. The
   device plugin is working.
3. `nvidia-smi` prints a non-empty topology section. If it does not, DCGM
   will still start but some fields (NVLink topology, peer-to-peer) will be
   missing.

### 2.4 DCGM-exporter scrape (artefact D)

With `serviceMonitor.enabled: true` above, the chart creates a
`ServiceMonitor` that kube-prometheus-stack picks up automatically. Confirm
the scrape target is live:

```bash
kubectl -n gpu-operator get servicemonitor nvidia-dcgm-exporter -o yaml \
  | grep -E 'endpoints:|port:|interval:'
```

Then from Prometheus (port-forward or UI), run:

```
up{job="nvidia-dcgm-exporter"}
```

Expected: one `1` series per GPU node. A `0` means Prometheus discovered the
target but the scrape failed; check the exporter pod's logs
(`kubectl -n gpu-operator logs ds/nvidia-dcgm-exporter-ds`).

If kube-prometheus-stack is **not** in use, add a raw scrape job:

```yaml
# prometheus.yml excerpt
- job_name: nvidia-dcgm-exporter
  scrape_interval: 15s
  kubernetes_sd_configs:
    - role: endpoints
  relabel_configs:
    - source_labels: [__meta_kubernetes_service_label_app_kubernetes_io_name]
      action: keep
      regex: nvidia-dcgm-exporter
```

### 2.5 Readiness signal (artefact E)

A clean baseline, taken before any inference workload runs, is the reference
point that every alert in this module compares against. Capture it:

```promql
# Per-node XID errors, cumulative. Should be 0 on a healthy fleet at rest.
sum by (Hostname) (DCGM_FI_DEV_XID_ERRORS)

# Per-GPU HBM in use. Should be < 1 GiB on an idle node (driver overhead).
DCGM_FI_DEV_FB_USED / 1024 / 1024

# SM active fraction from the profiling API. Should be ~0 at rest.
DCGM_FI_PROF_GR_ENGINE_ACTIVE

# Temperature band. Should be well below the GPU's spec throttle point.
DCGM_FI_DEV_GPU_TEMP
```

Now run a brief CUDA workload — the smoke pod from §2.3 extended with a
matrix-multiply benchmark, or any vLLM container the next exercise will use —
and confirm `DCGM_FI_DEV_FB_USED` jumps to the expected working-set size and
`DCGM_FI_PROF_GR_ENGINE_ACTIVE` approaches 1 during steady-state decode.
Screenshot or export the Prometheus graph; this is the "known-good" shape
every downstream exercise's alerts tune against.

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Versions pinned.** `values.yaml` pins the Operator chart version, the
   driver version, the toolkit version, and the DCGM-exporter image tag.
   No `latest`.
2. **Operator pods all Ready.** Every DaemonSet in `gpu-operator` namespace
   has one `Running` pod per GPU node, including the validator. `kubectl get
   events -n gpu-operator --sort-by=.lastTimestamp` is clean.
3. **Smoke pod works.** The `gpu-smoke` pod runs `nvidia-smi` and reports
   the expected GPU model and driver version. Exit code is 0.
4. **DCGM-exporter scraped.** `up{job="nvidia-dcgm-exporter"}` is 1 for every
   GPU node. `DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, and at least one
   `DCGM_FI_PROF_*` series return non-null values.
5. **XID baseline captured.** `DCGM_FI_DEV_XID_ERRORS` is 0 across the fleet
   at rest, and the learner has saved the query + screenshot.
6. **Idempotent re-install.** Re-running `helm upgrade --install` with the
   same `values.yaml` produces no diff and no pod restarts.
7. **Teardown documented.** The submission includes a `helm uninstall`
   command that cleans the namespace and leaves no orphan CRDs.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 10 / 14.

| # | Item | Points |
|---|---|---|
| 1 | Preflight checklist cites the pinned Operator release's support matrix | 2 |
| 2 | Chart version, driver version, and DCGM-exporter tag all pinned in `values.yaml` | 2 |
| 3 | All Operator DaemonSets reach `Running` on every GPU node, including the validator | 2 |
| 4 | Smoke pod runs `nvidia-smi` and reports expected driver / GPU model | 2 |
| 5 | Prometheus scrape target is up and DCGM core + profiling metrics are present | 2 |
| 6 | Baseline XID / HBM / temperature snapshot captured and included | 2 |
| 7 | Node taints + tolerations correctly scope Operator pods to GPU nodes | 2 |

## 5. Common mistakes

- **Host driver shadowing the Operator.** A pre-existing host-installed
  driver takes precedence over the Operator's DaemonSet-managed driver; the
  smoke pod's `nvidia-smi` reports the host version, not the pinned one.
  Either uninstall the host driver or set `driver.enabled=false` and pin the
  host version in version control.
- **Skipping the validator.** Disabling the validator to "unblock" a stuck
  install hides broken operands. The validator catches driver/toolkit/plugin
  mismatches at install time; fix the underlying operand instead.
- **Treating `DCGM_FI_DEV_GPU_UTIL` as throughput.** It is a boolean-over-time
  of "any kernel active". A single kernel occupying one SM reads 100 %. Use
  the `DCGM_FI_PROF_*` profiling fields for capacity planning.
- **Forgetting MIG label grouping.** On MIG-enabled nodes, each partition
  reports separately. Dashboards that group only by `Hostname` or `GPU-UUID`
  double-count or under-count; group by `GPU-UUID` **and** `GPU-I-ID`.
- **Scraping the exporter directly without a ServiceMonitor on a
  Prometheus-Operator cluster.** The hand-rolled scrape job works but is a
  parallel source of truth for scrape config; drift between it and
  kube-prometheus-stack is a classic pager cause. Prefer the ServiceMonitor
  when the Operator CRDs are available.
- **Omitting taints on GPU nodes.** Without a `NoSchedule` taint, non-GPU
  workloads land on GPU nodes, consume their non-GPU resources, and starve
  GPU pods of memory and CPU during a burst.
- **Leaving XID errors uninstrumented.** A single XID 48 (double-bit ECC) or
  XID 79 (GPU fallen off bus) in the logs with no alert means the node will
  wedge mid-serve. Alert on any new XID; module 110 wires the SLO-style
  burn-rate on top of this baseline.
- **Not re-running `helm upgrade` after a cluster version bump.** The
  Operator pins compatible versions per Kubernetes minor; a surprise cluster
  upgrade can leave operands in a limbo state. Re-run `helm upgrade` as part
  of the cluster-upgrade runbook.

## 6. References

- NVIDIA. *GPU Operator Overview.* https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html
  — official reference for the operands, the `ClusterPolicy` CRD, and the
  platform support matrix.
- NVIDIA. *GPU Operator Platform Support Matrix.*
  https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/platform-support.html
  — the authoritative source for driver / toolkit / Kubernetes version
  combinations that are tested together.
- NVIDIA. *Data Center GPU Manager (DCGM) User Guide.*
  https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/overview.html —
  canonical description of the DCGM field IDs referenced in §1 and §2.5.
- NVIDIA. *DCGM Exporter.* https://github.com/NVIDIA/dcgm-exporter — exporter
  source, default field CSV, and ServiceMonitor samples.
- Kubernetes. *Scheduling GPUs.*
  https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/ — the
  upstream contract between the device plugin and the scheduler.
- Prometheus Operator. *ServiceMonitor API.*
  http://web.archive.org/web/20240613033758/https://prometheus-operator.dev/docs/operator/api/ — reference for the
  CRD the chart creates when `serviceMonitor.enabled` is true.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — not directly invoked by this base install, but telemetry gathered here
  is the substrate the ML-ops security controls rely on in later modules.
- [mitre-atlas](https://atlas.mitre.org/) — ATLAS techniques around model
  availability and resource-exhaustion mapping use fleet telemetry; this
  exercise is their data substrate.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline. The NIST AI RMF "Measure" function depends on
  reliable telemetry from the serving plane, which starts here.
