# Solution — Exercise 03: MIG, MPS, and DRA Sharing Walkthrough

> Paired learning file: [`lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-03-mig-mps-and-dra-sharing-walkthrough.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-109-autoscaling-fleet-and-resilience/exercises/exercise-03-mig-mps-and-dra-sharing-walkthrough.md)
> Module: `mod-109-autoscaling-fleet-and-resilience`
> Type: implementation / walkthrough

## 1. Solution overview

The learner stands up three ways to share one physical GPU across multiple
workloads on Kubernetes, side-by-side, and shows how each one presents to
the scheduler and to the workload:

1. **MIG (Multi-Instance GPU)** — hardware partitioning on A100 / H100 /
   H200 class GPUs. Each partition has its own SMs, HBM slice, and L2
   cache. Strong isolation, fixed-size profiles, requires driver / BIOS
   support.
2. **MPS (Multi-Process Service)** — software time-slicing with a shared
   CUDA context. Good throughput for many small kernels, no isolation
   between tenants, no HBM partitioning (you share the same frame-buffer).
3. **DRA (Dynamic Resource Allocation)** — the Kubernetes CRD surface for
   requesting a *structured* device claim rather than an opaque integer
   resource. On GPUs, DRA lets a pod request "a MIG partition of at least
   X GiB" or "MPS access with Y % quota".

The three artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Decision matrix | Markdown table | Rows per workload class (prefill, decode, draft, batch), columns per sharing mode; recommendation with the second-order lever |
| B — Walkthrough — MIG | Node config + pod YAML + evidence | One A100/H100/H200 split into named profiles; two pods run on separate partitions; `nvidia-smi` inside each shows only its own partition |
| C — Walkthrough — MPS | Daemonset config + pod YAML + evidence | Two pods on one GPU via MPS; `vllm` serves from one, a smaller tenant from the other; both complete without crash |

The learner will **not** typically run all three in production on the same
node — the purpose of the drill is to pick one, with an informed
alternative. The DRA walkthrough is the newer surface and is the one that
every major Kubernetes distribution is converging on.

### Pick one per workload class

The decision matrix in artefact A is the point of the exercise. The
defaults, defended below, are:

| Workload class | Sharing mode | Why |
|---|---|---|
| **Decode** (steady, small per-request GPU slice) | **MIG** | Memory-bandwidth-bound; needs hard HBM partitioning so a neighbor's burst doesn't starve its bandwidth |
| **Prefill** (bursty, large per-request GPU slice) | **Whole GPU** | A single prefill of a long prompt saturates HBM; sharing wastes isolation overhead for no gain |
| **Draft model in speculative decoding** | **MIG** small slice or whole GPU co-resident | 1B-class draft fits a 10 GB MIG slice; isolation keeps the target decode's HBM budget intact — see [[exercise-01-draft-target-speculative-deployment-on-vllm]] |
| **Batch / embeddings / low-priority** | **MPS** | Throughput workloads with short kernels benefit from MPS's shared CUDA context; isolation is not a hard requirement |
| **CI / smoke tests** | **MIG** smallest profile | Tiny, deterministic footprint; co-resident with production is fine when the hardware isolates |
| **Multi-tenant SaaS** | **MIG** (if hardware supports) or **dedicated GPUs** | Hardware isolation is the only answer that survives a noisy-neighbor incident |

### Why three mechanisms exist at all

None of these replaces the others. They sit at different points on the
isolation × flexibility curve.

- **MIG** is a *hardware* partition. Blast-radius of one tenant's crash is
  bounded to its partition. Costs: profiles are fixed (`1g.10gb`, `2g.20gb`,
  `3g.40gb`, `7g.80gb` on an 80 GiB A100; profile menus differ on H100 /
  H200), profile set is chosen when MIG mode is enabled on the device, and
  changing profiles requires draining and re-partitioning the device.
  Reference: [NVIDIA MIG User Guide](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/).
- **MPS** is *software* time-slicing with a shared CUDA context. All clients
  share HBM (no partitioning). A hang in one client's kernel can affect
  others. Useful when the workloads cooperate — same team, same tenant.
  Reference: [NVIDIA MPS Documentation](https://docs.nvidia.com/deploy/mps/).
- **DRA** is the *Kubernetes API* for structured device claims, replacing
  the integer-resource model (`nvidia.com/gpu: 1`) with a `ResourceClaim`
  pointing to a `DeviceClass` that knows about partitions and parameters.
  Reference: [Kubernetes DRA documentation](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/).
  Verify GA / beta status against the pinned Kubernetes release — the API
  moved from alpha to beta between recent minors.

The GPU Operator from [[exercise-01-gpu-operator-and-dcgm-base-install]]
installs the operands for MIG and MPS; DRA requires the NVIDIA DRA driver
in addition.

## 2. Implementation — worked walkthrough

The commands below assume an **A100 80 GiB** or **H100/H200** GPU with MIG
support, the GPU Operator from ex 01 installed, and `kubectl` targeting a
cluster at a Kubernetes version that supports DRA at the stability tier
(alpha / beta / stable) declared in the pinned release notes.

### 2.1 Decision matrix (artefact A)

A worked, defensible row for each workload class. Reviewer scores method,
not the specific pick.

| Workload | First-cut pick | Second-order lever |
|---|---|---|
| Decode 70B (1 replica/GPU, 8192 ctx) | Whole GPU (TP=1) | If idle at night, enable MIG and run a `1g.10gb` draft for a different model |
| Decode 7B (4 replicas/node of 8 GPUs) | MIG `1g.10gb` × 7 per GPU | Promote to `2g.20gb` if HBM pressure from KV grows |
| Prefill pool for 128 k prompts | Whole GPU | Never share; one long prefill can swallow the whole HBM |
| Llama-3.2-1B draft co-located | MIG `1g.10gb` | If acceptance rate is high enough to make the draft the bottleneck, promote to `2g.20gb` |
| Embeddings (BGE-large, bursty) | MPS, quota 30 % | If latency SLO tightens, move to MIG `1g.10gb` |
| CI smoke test, 10 min runs | MIG `1g.10gb` | None — short and deterministic |

### 2.2 MIG walkthrough (artefact B)

Enable MIG mode on the device (the Operator's MIG Manager handles this on
Kubernetes; the raw `nvidia-smi` form is shown below for clarity).

```bash
# On the GPU node, out-of-band (Operator does this via the MIG Manager):
nvidia-smi -i 0 -mig 1
nvidia-smi mig -i 0 -cgi 1g.10gb,1g.10gb,1g.10gb,1g.10gb,1g.10gb,1g.10gb,1g.10gb -C
```

Seven `1g.10gb` instances on an 80 GiB A100. The "7" cap is a hardware
limit; the profile menus (`1g.10gb`, `2g.20gb`, `3g.40gb`, `7g.80gb`) are
fixed per device and listed in the MIG user guide.

Within the GPU Operator, express the same via the `ClusterPolicy` and
`mig-manager` ConfigMap:

```yaml
# mig-config.yaml (applied by the Operator)
apiVersion: v1
kind: ConfigMap
metadata:
  name: default-mig-parted-config
  namespace: gpu-operator
data:
  config.yaml: |
    version: v1
    mig-configs:
      all-1g.10gb:
        - devices: all
          mig-enabled: true
          mig-devices:
            "1g.10gb": 7
```

```yaml
# Label the nodes that should adopt the "all-1g.10gb" profile:
# kubectl label node <gpu-node> nvidia.com/mig.config=all-1g.10gb
```

Verify the device plugin now advertises per-partition resources:

```bash
kubectl describe node <gpu-node> | grep nvidia.com
# Expected:
#   nvidia.com/mig-1g.10gb:   7
```

Run two pods on separate partitions:

```yaml
# mig-pod-a.yaml
apiVersion: v1
kind: Pod
metadata:
  name: mig-a
spec:
  restartPolicy: Never
  containers:
    - name: smi
      image: nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04
      command: ["bash", "-lc", "nvidia-smi && sleep 60"]
      resources:
        limits:
          nvidia.com/mig-1g.10gb: 1
---
# mig-pod-b.yaml — identical, different name
apiVersion: v1
kind: Pod
metadata:
  name: mig-b
spec:
  restartPolicy: Never
  containers:
    - name: smi
      image: nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04
      command: ["bash", "-lc", "nvidia-smi && sleep 60"]
      resources:
        limits:
          nvidia.com/mig-1g.10gb: 1
```

Inside each pod, `nvidia-smi` reports a single MIG-instance device, not the
whole A100. That is the evidence that partitioning is enforced at the
driver and hardware layer.

```
+--------------------------------------------------------------------------------+
| MIG devices:                                                                   |
+----------------+--------+---------+---------+------+-------+------+------------+
| GPU   GI   CI  | MIG    | Compute | Shared  |      |       |      |            |
| ID    ID   ID  | Dev    | SMs     | HBM     |      |       |      |            |
+================+========+=========+=========+======+=======+======+============+
|   0    7    0  | 0      |      14 | 10240 MiB                                  |
+----------------+--------+---------+---------+------+-------+------+------------+
```

(Values are illustrative — exact SM count per `1g` profile depends on the
GPU generation; verify against the pinned driver's MIG user guide.)

### 2.3 MPS walkthrough (artefact C)

MIG mode must be **off** for MPS. If the node is still partitioned, flip it
back:

```bash
nvidia-smi -i 0 -mig 0
```

In the GPU Operator, enable MPS via the `ClusterPolicy`:

```yaml
# mps-values.yaml (apply via helm upgrade --reuse-values ...)
mps:
  enabled: true
devicePlugin:
  config:
    name: nvidia-device-plugin-mps
    data:
      mps-config.yaml: |
        version: v1
        sharing:
          mps:
            resources:
              - name: nvidia.com/gpu
                replicas: 4
```

`replicas: 4` means one physical GPU is advertised as **4 virtual
devices** sharing a single CUDA context via MPS. The device plugin now
exposes `nvidia.com/gpu: 4` on the node for scheduling purposes.

Run two pods against the same GPU:

```yaml
# mps-pod-serve.yaml — primary tenant, a tiny vLLM
apiVersion: v1
kind: Pod
metadata:
  name: mps-serve
spec:
  restartPolicy: Never
  containers:
    - name: vllm
      image: vllm/vllm-openai:<pinned>
      args: ["--model", "facebook/opt-125m", "--host", "0.0.0.0", "--port", "8000"]
      resources:
        limits:
          nvidia.com/gpu: 1
---
# mps-pod-embed.yaml — second tenant, embeddings
apiVersion: v1
kind: Pod
metadata:
  name: mps-embed
spec:
  restartPolicy: Never
  containers:
    - name: embed
      image: ghcr.io/huggingface/text-embeddings-inference:<pinned>
      args: ["--model-id", "BAAI/bge-small-en-v1.5", "--port", "8080"]
      resources:
        limits:
          nvidia.com/gpu: 1
```

Both pods land on the same physical GPU; `nvidia-smi` on the node (not
inside the pod) shows **two processes**, both attached to the MPS daemon:

```
+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI  CI        PID   Type   Process name              GPU Memory      |
|    0   -   -       1234    M+C    nvidia-cuda-mps-server     N MiB          |
|    0   -   -       5678    M+C    python (vllm)              N MiB          |
|    0   -   -       9012    M+C    text-embeddings-infer      N MiB          |
+-----------------------------------------------------------------------------+
```

The `M+C` process type is the MPS signature.

### 2.4 DRA walkthrough (companion to artefacts B and C)

With the NVIDIA DRA driver installed, pods request a device via
`ResourceClaimTemplate` instead of `nvidia.com/gpu`. The shape is
structured, not an integer.

```yaml
# dra-mig-claim.yaml
apiVersion: resource.k8s.io/v1beta1
kind: ResourceClaimTemplate
metadata:
  name: one-small-mig
spec:
  spec:
    devices:
      requests:
        - name: gpu
          deviceClassName: mig.nvidia.com
          selectors:
            - cel:
                expression: "device.attributes['nvidia.com/profile'] == '1g.10gb'"
---
apiVersion: v1
kind: Pod
metadata:
  name: dra-mig-pod
spec:
  restartPolicy: Never
  resourceClaims:
    - name: gpu
      resourceClaimTemplateName: one-small-mig
  containers:
    - name: smi
      image: nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04
      command: ["bash", "-lc", "nvidia-smi && sleep 60"]
      resources:
        claims:
          - name: gpu
```

The DRA driver resolves the claim against the fleet's inventory of MIG
partitions and binds one to the pod. The pod sees the same thing as in
§2.2 — a single MIG-instance device — but the scheduler picked it
**dynamically** instead of requiring the fleet to pre-advertise a fixed
`nvidia.com/mig-1g.10gb` counter per node.

Verify the pinned Kubernetes release's DRA stability tier (alpha / beta /
GA) before relying on DRA for production; the API has moved between
versions. See the Kubernetes DRA concepts page cited in §6.

## 3. Validation steps

A reviewer validating a learner submission performs the following in order.

1. **Decision matrix present and defended.** Every row explains the first-
   cut pick and names a lever for the second cut. Not just "MIG good MPS
   bad".
2. **MIG enabled correctly.** On the MIG node, `nvidia-smi mig -lgip`
   shows the active profiles; `kubectl describe node` advertises the
   `nvidia.com/mig-<profile>` resources.
3. **Two MIG pods isolated.** Each pod's `nvidia-smi` reports **one** MIG
   partition, not the whole GPU. HBM visible to each matches the profile.
4. **MPS enabled correctly.** The MPS daemon pod from the Operator is
   `Running` on the node. The device plugin advertises the inflated
   `nvidia.com/gpu` count.
5. **Two MPS pods co-resident.** Node-level `nvidia-smi` shows both
   processes with the `M+C` type attached to the MPS server. Both pods
   complete their smoke workload without crash.
6. **Mode-switching evidence.** The learner documented draining MIG before
   enabling MPS (or vice versa). MIG and MPS are not simultaneous on the
   same device.
7. **DRA (if scoped).** `ResourceClaim` is `Allocated`, pod binds to a MIG
   partition chosen by the DRA driver. Fallback to the `nvidia.com/mig-*`
   path is acceptable if DRA is pre-GA on the cluster — but the learner
   must call this out explicitly.

## 4. Rubric / review checklist

Score each item 0 (missing), 1 (partial), 2 (fully correct). Passing: ≥ 12 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Decision matrix covers at least 4 workload classes with defended picks | 2 |
| 2 | MIG profile menu matches the device; partition command is correct | 2 |
| 3 | Two pods on separate MIG partitions prove hardware isolation | 2 |
| 4 | MPS Operator config advertises the inflated GPU count correctly | 2 |
| 5 | Two pods co-resident via MPS; `M+C` process type observed | 2 |
| 6 | Mode-switch evidence (MIG off before MPS, or vice versa) is explicit | 2 |
| 7 | DRA walkthrough (or justified skip) with stability tier documented | 2 |
| 8 | Common mistakes from §5 that match the lab setup are called out | 2 |

## 5. Common mistakes

- **Running MIG and MPS on the same GPU at the same time.** They are
  mutually exclusive; MPS requires MIG off. Switching needs the device
  drained first. Learners often set `mig.strategy=mixed` in the Operator
  and then "also enable MPS" and find pods stuck Pending with no useful
  error.
- **Picking MPS for multi-tenant isolation.** MPS shares a CUDA context;
  one client's hang can block the others, and HBM is shared. MPS is for
  cooperating workloads, not adversarial neighbors.
- **Ignoring HBM when picking a MIG profile.** A `1g.10gb` slice has 10 GiB
  of HBM — enough for a 1B-class model, nowhere near enough for a 7B at
  FP16. Match the profile to the model + KV budget before claiming it.
- **Expecting MIG profiles to be arbitrary.** Profiles are discrete per
  device; the menu is fixed. You cannot ask for `1.5g.15gb`.
- **MIG re-partitioning while serving.** Changing the profile mix on a
  device requires drain. Doing it in place while pods are running will
  either fail or (worse) terminate pods abruptly. Treat re-partition as a
  node-level maintenance event.
- **Using MPS without `nvidia-cuda-mps-control`.** The Operator provisions
  the control daemon; a raw CUDA image without it will not pick up MPS
  even when the environment variables are set.
- **Reporting per-pod `nvidia-smi` on MPS and concluding it has
  "isolation".** On MPS, each pod's `nvidia-smi` sees the whole GPU (minus
  the cgroup view). The isolation evidence is at the **node** level; MPS
  does not partition the HBM.
- **Treating DRA as a drop-in for `nvidia.com/gpu`.** DRA changes the pod
  shape (`resourceClaims:` and `claims:` at the container). Backing it
  into an existing `Deployment` means new labels, a new `PodSpec` version,
  and a Kubernetes release that supports the API tier your DRA driver
  needs. Verify against the pinned release.

## 6. References

- NVIDIA. *Multi-Instance GPU (MIG) User Guide.*
  https://docs.nvidia.com/datacenter/tesla/mig-user-guide/ — authoritative
  reference for profile menus per GPU generation, partitioning commands,
  and driver requirements.
- NVIDIA. *Multi-Process Service (MPS) Documentation.*
  https://docs.nvidia.com/deploy/mps/ — reference for the MPS control
  daemon, client / server protocol, and compatibility notes.
- NVIDIA. *GPU Operator — GPU Sharing.*
  https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html
  — operator-level configuration for MIG Manager, MPS, and time-slicing.
- Kubernetes. *Dynamic Resource Allocation.*
  https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/
  — the upstream DRA API surface and its stability tier per release.
- NVIDIA. *k8s-dra-driver.* https://github.com/NVIDIA/k8s-dra-driver — the
  DRA driver for NVIDIA GPUs; selector attributes and `DeviceClass`
  examples.
- NVIDIA. *Device Plugin for Kubernetes.*
  https://github.com/NVIDIA/k8s-device-plugin — the integer-resource path
  (`nvidia.com/gpu`, `nvidia.com/mig-*`) that pre-dates DRA.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — ML10 (model theft) and ML7 (transfer-learning attack) raise the stakes
  on tenant isolation. MIG is the hardware-level answer.
- [mitre-atlas](https://atlas.mitre.org/) — ATLAS techniques around
  resource-exhaustion and cross-tenant inference leakage are mitigated by
  hardware isolation (MIG) over software sharing (MPS).
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  governance baseline; MIG vs. MPS choice is part of the "Measure" and
  "Manage" functions when documenting tenant-isolation controls.
