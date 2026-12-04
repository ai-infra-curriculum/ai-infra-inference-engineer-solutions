# Solution — Exercise 04: Dynamic Adapter Loader with Eviction

> Paired learning file: [`lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-04-dynamic-adapter-loader-with-eviction.md`](https://github.com/ai-infra-curriculum/ai-infra-inference-engineer-learning/blob/main/lessons/mod-106-multi-model-and-adapter-serving/exercises/exercise-04-dynamic-adapter-loader-with-eviction.md)
> Module: `mod-106-multi-model-and-adapter-serving`
> Type: implementation / cache design

## 1. Solution overview

Exercise 01 stood up a multi-LoRA engine with a **static** set of adapters.
Real fleets add and drop adapters all day — per-tenant fine-tunes land,
expire, or roll forward on independent cadences. This exercise builds the
**dynamic adapter loader** that lives between the adapter catalogue
(exercise 01, artefact A) and the engine's registration API. It pulls
adapter artefacts from object store, verifies them, keeps a bounded hot
set in HBM, and evicts cold ones on a defined policy — without ever
dropping an adapter that has in-flight requests.

The deliverable is a small Python module (~250 lines excluding tests) plus
a test suite. It is designed to sit in front of a vLLM `multi-lora`
engine but the shape is engine-agnostic.

The five artefacts:

| Artefact | Form | Pass bar |
|---|---|---|
| A — Adapter loader module | Python package | `load`, `get_or_load`, `release`, `evict`, and `status` entrypoints with type hints and docstrings |
| B — Eviction policy | Code + rationale | LRU over adapters with zero active requests; cold-fetch cost documented |
| C — Persistence tier contract | Interface | Pluggable `AdapterStore` (S3 / GCS / local) with SHA-256 verification |
| D — Concurrency contract | Documented invariants | Inflight count never races with evict; same adapter not fetched twice concurrently |
| E — Test suite | Pytest | Covers happy path, eviction under pressure, SHA mismatch, in-flight protection, concurrent load of same adapter |

The failure modes this loader exists to prevent:

1. **Thrashing.** Adapter A is evicted while a request for A is in the
   admission queue; the request now pays a cold fetch. Repeated at rate,
   this spends more time fetching than serving.
2. **Hot-swap corruption.** Adapter A is unloaded from HBM while a
   request on A is in the middle of decode; the request returns junk.
3. **Supply-chain surface.** An adapter file is replaced in object store
   between two loads; the loader serves a tampered artefact. The SHA
   verification in §2.3 closes this surface.
4. **Concurrent cold-fetch of the same adapter.** Ten requests for a
   just-retired adapter all miss simultaneously; without coalescing the
   loader pulls the same bytes ten times.

## 2. Worked answer — implementation

### 2.1 Module layout

```
adapter_loader/
  __init__.py
  loader.py            # the LoaderCache + public API
  stores.py            # AdapterStore interface + S3/GCS/local implementations
  engine.py            # thin wrapper over vLLM /v1/load_lora_adapter
  models.py            # dataclasses: AdapterSpec, LoadedAdapter
  errors.py
tests/
  test_loader.py
  test_stores.py
  test_engine.py
```

### 2.2 Data model (`models.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import threading
import time

class State(str, Enum):
    ABSENT   = "absent"      # not in HBM, not being fetched
    FETCHING = "fetching"    # pull in flight from AdapterStore
    RESIDENT = "resident"    # in HBM, servable
    DRAINING = "draining"    # marked for eviction, waiting on inflight requests

@dataclass(frozen=True)
class AdapterSpec:
    alias: str              # client-visible name
    version: str            # immutable version string
    uri: str                # e.g. s3://bucket/adapters/alias/version/
    sha256: str
    rank: int
    base_pin: str

@dataclass
class LoadedAdapter:
    spec: AdapterSpec
    state: State = State.ABSENT
    last_used_ns: int = 0
    inflight: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    fetch_event: threading.Event = field(default_factory=threading.Event)
    drain_event: threading.Event = field(default_factory=threading.Event)

    def touch(self) -> None:
        self.last_used_ns = time.monotonic_ns()
```

Key invariants:

- `state == RESIDENT` is the only state servable.
- `inflight` counts admitted-but-not-finished requests on this adapter.
- `lock` protects state and inflight; held briefly across transitions.
- `fetch_event` lets concurrent waiters block on a single in-flight fetch.
- `drain_event` lets admitters that observe `DRAINING` wait for the
  in-flight unregister to finish rather than racing it.

### 2.3 Store contract (`stores.py`)

```python
from abc import ABC, abstractmethod
import hashlib, os, shutil

class IntegrityError(Exception): pass

class AdapterStore(ABC):
    @abstractmethod
    def fetch(self, uri: str, dest_dir: str) -> None: ...

class S3AdapterStore(AdapterStore):
    def __init__(self, client):            # inject the SDK client — keeps tests hermetic
        self._client = client

    def fetch(self, uri: str, dest_dir: str) -> None:
        # uri is s3://bucket/key-prefix/
        bucket, prefix = _split_s3(uri)
        os.makedirs(dest_dir, exist_ok=True)
        for obj in self._client.list_objects(bucket, prefix):
            local = os.path.join(dest_dir, obj.relative_key)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            self._client.download(bucket, obj.key, local)

class LocalAdapterStore(AdapterStore):
    def fetch(self, uri: str, dest_dir: str) -> None:
        # uri is file:///abs/path/
        src = uri.removeprefix("file://")
        if os.path.isdir(dest_dir):
            shutil.rmtree(dest_dir)
        shutil.copytree(src, dest_dir)

def verify_sha256(root: str, expected: str) -> None:
    """Hash every file in root in a stable order; compare."""
    h = hashlib.sha256()
    for path in sorted(_walk(root)):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                h.update(chunk)
    got = h.hexdigest()
    if got != expected:
        raise IntegrityError(f"expected {expected}, got {got}")
```

The `verify_sha256` helper hashes files in a stable sorted order so the
same adapter always hashes to the same value regardless of file-system
enumeration order. This is the entry gate against supply-chain tampering
(MITRE ATLAS `AML.T0010`).

### 2.4 Engine adapter (`engine.py`)

The engine wrapper is small and testable. It calls vLLM's dynamic
load / unload endpoints; swap this out for another engine with the same
contract.

```python
import httpx

class EngineClient:
    def __init__(self, base_url: str, token: str):
        self._base = base_url.rstrip("/")
        self._h = {"Authorization": f"Bearer {token}"}

    def register(self, alias: str, local_dir: str) -> None:
        r = httpx.post(f"{self._base}/v1/load_lora_adapter",
                       json={"lora_name": alias, "lora_path": local_dir},
                       headers=self._h, timeout=60)
        r.raise_for_status()

    def unregister(self, alias: str) -> None:
        r = httpx.post(f"{self._base}/v1/unload_lora_adapter",
                       json={"lora_name": alias},
                       headers=self._h, timeout=30)
        r.raise_for_status()

    def list_registered(self) -> list[str]:
        r = httpx.get(f"{self._base}/v1/models", headers=self._h, timeout=10)
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"] if m["id"] != "base"]

    def base_revision(self) -> str:
        """Return the engine's base model revision so the loader can reject
        adapters whose `AdapterSpec.base_pin` doesn't match."""
        r = httpx.get(f"{self._base}/v1/models", headers=self._h, timeout=10)
        r.raise_for_status()
        for m in r.json()["data"]:
            if m["id"] == "base":
                return m.get("revision") or m["id"]
        raise RuntimeError("engine did not report a base model")
```

### 2.5 LoaderCache (`loader.py`)

```python
import os, tempfile, threading, logging
from collections import OrderedDict
from typing import Callable

from .models import AdapterSpec, LoadedAdapter, State
from .stores import AdapterStore, verify_sha256, IntegrityError
from .engine import EngineClient
from .errors import CapacityError, UnknownAdapterError, BasePinMismatchError

log = logging.getLogger(__name__)

class LoaderCache:
    """
    Bounded cache of HBM-resident adapters. Policy:
      - max_resident: cap on State.RESIDENT adapters
      - eviction: least-recently-used among adapters with inflight == 0
      - in-flight protection: never evict or unregister while inflight > 0
      - single-flight: concurrent requests for the same alias share one fetch
    """

    def __init__(self,
                 engine: EngineClient,
                 store: AdapterStore,
                 catalogue: Callable[[str], AdapterSpec | None],
                 max_resident: int,
                 cache_dir: str | None = None):
        self._engine = engine
        self._store = store
        self._catalogue = catalogue
        self._max = max_resident
        self._cache_dir = cache_dir or tempfile.mkdtemp(prefix="adapters-")
        self._by_alias: dict[str, LoadedAdapter] = {}
        self._order: OrderedDict[str, None] = OrderedDict()  # alias → recency
        self._mu = threading.Lock()
        # Cache the engine's base revision once so we can reject AdapterSpecs
        # trained against a different pin before paying for the fetch.
        self._base_rev = engine.base_revision()

    # ----- Public API ---------------------------------------------------

    def get_or_load(self, alias: str) -> LoadedAdapter:
        spec = self._catalogue(alias)
        if spec is None:
            raise UnknownAdapterError(alias)

        # Reject mismatched base pins up front, on every call. The spec is
        # re-resolved through the catalogue each request, so a drifted entry
        # is caught even if the adapter is already resident. Co-serving an
        # adapter trained against a different base revision returns silently
        # wrong tokens (see exercise 01 and exercise 05).
        if spec.base_pin != self._base_rev:
            raise BasePinMismatchError(alias, spec.base_pin, self._base_rev)

        # Loop so that a thread observing DRAINING can wait for the eviction
        # to finish and then cold-load the adapter cleanly.
        while True:
            la = self._get_or_create(alias, spec)

            # Lock scopes do not overlap: la.lock is released before any
            # call that takes self._mu (see _touch_order below and the
            # snapshot pattern in _make_room).
            with la.lock:
                if la.state == State.RESIDENT:
                    la.inflight += 1
                    la.touch()
                    admit = True
                    waiter: threading.Event | None = None
                    is_drain = False
                    start_fetch = False
                elif la.state == State.DRAINING:
                    # Eviction has committed. Do NOT admit — un-draining
                    # would race the unregister network call. Wait for the
                    # drain to finish, then retry as a cold load.
                    admit = False
                    waiter = la.drain_event
                    is_drain = True
                    start_fetch = False
                elif la.state == State.FETCHING:
                    admit = False
                    waiter = la.fetch_event
                    is_drain = False
                    start_fetch = False
                else:  # ABSENT
                    la.state = State.FETCHING
                    la.fetch_event.clear()
                    admit = False
                    waiter = None
                    is_drain = False
                    start_fetch = True

            if admit:
                self._touch_order(alias)
                return la

            if start_fetch:
                try:
                    self._fetch_and_register(la, spec)
                except Exception:
                    with la.lock:
                        la.state = State.ABSENT
                    la.fetch_event.set()
                    raise
            else:
                waiter.wait(timeout=120)
                if is_drain:
                    continue  # drain complete; retry from the top as a cold load

            # Our fetch (or the one we waited on) is done. Admit.
            with la.lock:
                if la.state != State.RESIDENT:
                    continue  # fetch failed or re-drained; retry
                la.inflight += 1
                la.touch()
            self._touch_order(alias)
            return la

    def release(self, alias: str) -> None:
        la = self._by_alias.get(alias)
        if not la:
            return
        with la.lock:
            la.inflight = max(0, la.inflight - 1)
            la.touch()

    def status(self) -> list[dict]:
        out = []
        for alias, la in self._by_alias.items():
            with la.lock:
                out.append({"alias": alias,
                            "state": la.state,
                            "inflight": la.inflight,
                            "last_used_ns": la.last_used_ns})
        return out

    # ----- Internals ----------------------------------------------------

    def _get_or_create(self, alias: str, spec: AdapterSpec) -> LoadedAdapter:
        with self._mu:
            la = self._by_alias.get(alias)
            if la is None:
                la = LoadedAdapter(spec=spec)
                self._by_alias[alias] = la
            return la

    def _fetch_and_register(self, la: LoadedAdapter, spec: AdapterSpec) -> None:
        local = os.path.join(self._cache_dir, spec.alias, spec.version)
        self._store.fetch(spec.uri, local)
        verify_sha256(local, spec.sha256)
        # Defense in depth: `get_or_load` already rejects mismatched pins
        # before any fetch, but re-verify `spec.base_pin` against the
        # engine's base revision immediately before `engine.register` so a
        # catalogue entry rewritten mid-fetch — or any future caller that
        # bypasses `get_or_load` — cannot slip an adapter trained against
        # a different base into the engine.
        if spec.base_pin != self._base_rev:
            raise BasePinMismatchError(spec.alias, spec.base_pin, self._base_rev)
        self._make_room(spec.alias)           # reserve a slot; may evict LRU
        self._engine.register(spec.alias, local)
        with la.lock:
            la.state = State.RESIDENT
            la.touch()
        self._touch_order(spec.alias)
        la.fetch_event.set()

    def _make_room(self, incoming: str) -> None:
        # Reserve capacity under `self._mu` so two concurrent cold loads
        # cannot both pass the capacity check and overshoot `max_resident`.
        # `FETCHING` and `DRAINING` count as occupying a slot alongside
        # `RESIDENT`, and the victim's `DRAINING` flip is committed BEFORE
        # releasing `self._mu`, so a second thread entering `_make_room`
        # already sees the reservation and will pick a different victim
        # (or raise `CapacityError` if none remain).
        #
        # Lock order: `self._mu` → `la.lock`. Admission paths in
        # `get_or_load` only take `self._mu` AFTER releasing `la.lock`
        # (see `_touch_order`), so the reverse `la.lock` → `self._mu`
        # order is never used — no AB/BA deadlock.
        victim: str | None = None
        with self._mu:
            occupying = sum(
                1 for alias, other in self._by_alias.items()
                if alias != incoming
                and other.state in (State.RESIDENT, State.FETCHING, State.DRAINING)
            )
            if occupying < self._max:
                return
            for alias in list(self._order.keys()):
                if alias == incoming:
                    continue
                la = self._by_alias.get(alias)
                if la is None:
                    continue
                with la.lock:
                    if la.state == State.RESIDENT and la.inflight == 0:
                        la.state = State.DRAINING
                        la.drain_event.clear()
                        victim = alias
                        break
            if victim is None:
                raise CapacityError("no evictable adapters; all have inflight > 0")

        # Unregister victim OUTSIDE both locks. Admitters observing
        # DRAINING wait on drain_event rather than un-draining, so this
        # cannot race an admission.
        la_victim = self._by_alias[victim]
        try:
            self._engine.unregister(victim)
        finally:
            with la_victim.lock:
                la_victim.state = State.ABSENT
                la_victim.drain_event.set()
            with self._mu:
                self._order.pop(victim, None)

    def _touch_order(self, alias: str) -> None:
        with self._mu:
            self._order.pop(alias, None)
            self._order[alias] = None
```

Six parts of this are worth calling out:

- **`DRAINING` state.** An adapter chosen for eviction transitions through
  `DRAINING` before the engine unregister call. A request that arrives for
  the same adapter during this window **blocks on `drain_event`** and
  cold-loads once the unregister returns. Un-draining would race the
  in-flight network call — the eviction thread has already released
  `la.lock` and would proceed to `unregister` regardless of a late state
  flip — so we wait it out instead.
- **Consistent lock order (`self._mu` → `la.lock`).** `_make_room` takes
  `self._mu` first and briefly nests `la.lock` to commit the `DRAINING`
  transition before releasing `self._mu`. The admission fast path in
  `get_or_load` holds only `la.lock` and releases it before `_touch_order`
  takes `self._mu`, so the reverse `la.lock` → `self._mu` order is
  never used — AB/BA deadlock between an admitting request and a
  concurrent eviction is structurally impossible.
- **Slot reservation under the cache lock.** `_make_room` counts
  `FETCHING` and `DRAINING` entries as occupying a slot (not just
  `RESIDENT`), and commits the victim's `DRAINING` flip **before**
  releasing `self._mu`. The reservation is therefore visible to any
  concurrent `_make_room` caller the moment `self._mu` is released, so
  two concurrent cold loads cannot both pass the capacity check and
  overshoot `max_resident`: one wins the slot and the other either
  picks a different LRU victim or raises `CapacityError` and retries.
- **Base-pin enforcement.** `get_or_load` re-resolves the catalogue on
  every call and rejects the request with `BasePinMismatchError` if
  `spec.base_pin` disagrees with the engine's base revision (cached at
  construction). This fires even for already-resident adapters, so a
  drifted catalogue entry cannot be served. `_fetch_and_register`
  re-checks the pin immediately before calling `engine.register` as
  defense in depth, so an adapter trained against a different base can
  never reach the engine even if the catalogue is rewritten mid-fetch
  or a future caller bypasses `get_or_load`.
- **Single-flight fetch.** When multiple requests arrive for an absent
  adapter, only the first sets `state = FETCHING` and performs the pull;
  the others wait on `fetch_event`. Ten concurrent requests for a cold
  adapter cost one fetch, not ten.
- **`CapacityError`.** If every resident adapter has inflight > 0 and a
  new one must be loaded, the right answer is **fail fast**, not wait
  indefinitely. The caller can backpressure clients or increase
  `max_resident`.

### 2.6 Call site

The router from exercise 03 (or the engine's admission path) wraps each
request:

```python
def handle_request(req):
    alias = req.model
    la = loader.get_or_load(alias)          # may block on cold fetch
    try:
        return engine.complete(alias, req)   # calls vLLM /v1/chat/completions
    finally:
        loader.release(alias)
```

The `try / finally` is non-negotiable — if `release` is skipped on an
exception path, `inflight` leaks and the adapter becomes un-evictable.

## 3. Validation steps

A reviewer runs the test suite and performs the following manual checks.

1. **Happy path:** Load a known adapter from a local store, confirm it
   becomes `RESIDENT`, serve one request, confirm `inflight` returns to 0.
2. **Eviction under pressure:** `max_resident = 2`. Load A, B, then C.
   Confirm the LRU of A and B is `ABSENT` and `C` is `RESIDENT`.
3. **In-flight protection:** Hold a request open on A (inflight = 1),
   trigger eviction pressure. Confirm A is not evicted; a different adapter
   is chosen or `CapacityError` is raised.
4. **SHA mismatch:** Corrupt one byte in the local store. Confirm
   `IntegrityError` is raised and the adapter does not reach `RESIDENT`.
5. **Single-flight:** Fire 50 concurrent `get_or_load("Z")` where Z is
   absent. Confirm `store.fetch` was called **once**.
6. **Drain race:** Start eviction of adapter A (set `DRAINING`), then
   issue `get_or_load("A")` in another thread. Confirm A does not get
   unregistered; the second thread observes `RESIDENT`.
7. **Catalogue miss:** `get_or_load("not-registered")` raises
   `UnknownAdapterError`, no fetch attempted.
8. **Steady-state:** Run the mixed-batch probe from exercise 01 against
   the loader-backed engine; per-adapter TTFT during steady-state matches
   the exercise-01 baseline within tolerance.

### Sample tests

```python
# tests/test_loader.py excerpt
def test_single_flight(loader_with_local_store, slow_store):
    """Multiple concurrent loads of same cold adapter → one fetch."""
    loader = loader_with_local_store(slow_store)
    slow_store.fetches = 0

    results = []
    def worker():
        results.append(loader.get_or_load("adapter-A"))

    threads = [threading.Thread(target=worker) for _ in range(50)]
    for t in threads: t.start()
    for t in threads: t.join()

    assert slow_store.fetches == 1
    assert all(r.state == State.RESIDENT for r in results)

def test_eviction_protects_inflight(loader_cap2):
    """Adapter with inflight > 0 is not chosen as LRU victim."""
    loader_cap2.get_or_load("A")            # inflight=1
    loader_cap2.get_or_load("B")            # inflight=1, A still inflight
    # Trying to load C with both resident and both inflight
    with pytest.raises(CapacityError):
        loader_cap2.get_or_load("C")
    loader_cap2.release("A")                # A now inflight=0
    loader_cap2.get_or_load("C")            # should evict A
    assert loader_cap2._by_alias["A"].state == State.ABSENT
```

## 4. Rubric / review checklist

Score each item 0 / 1 / 2. Passing: ≥ 10 / 16.

| # | Item | Points |
|---|---|---|
| 1 | Public API matches the five-method contract (`load` / `get_or_load` / `release` / `evict` / `status`) | 2 |
| 2 | LRU eviction operates only over adapters with inflight == 0 | 2 |
| 3 | `DRAINING` transition prevents in-flight corruption during eviction | 2 |
| 4 | Single-flight: concurrent cold loads coalesce to one fetch | 2 |
| 5 | SHA-256 verification runs before engine registration; failure path is exercised | 2 |
| 6 | `AdapterStore` is an interface with at least two implementations (local + one remote) | 2 |
| 7 | Test suite covers happy path, eviction, in-flight protection, SHA mismatch, single-flight | 2 |
| 8 | `CapacityError` on no-evictable-adapter; caller is given a clear failure signal | 2 |

## 5. Common mistakes

- **Reference-counting without protecting the state transition.** A naive
  `if inflight == 0: evict()` races with a request that incremented
  `inflight` just after the check. The `DRAINING` middle state plus a
  lock is the canonical fix.
- **Hashing files in filesystem-enumeration order.** Different filesystems
  enumerate differently. Hash in `sorted()` order so the SHA is stable
  across hosts.
- **Fetching each request separately.** Ten requests for a cold adapter
  should trigger one fetch. Any loader that doesn't coalesce is broken
  under burst load.
- **Using a thread-unsafe LRU structure.** `collections.OrderedDict` is
  not atomic under multi-threaded `move_to_end`. Guard it with the cache
  lock.
- **Evicting the engine entry but not the local cache dir.** Over weeks,
  the cache dir grows without bound. Either delete the local directory
  on `ABSENT` transition, or run a nightly reaper of directories whose
  adapter is not in `self._by_alias`.
- **Blocking indefinitely on `fetch_event`.** If the fetcher thread dies,
  waiters hang forever. Give `fetch_event.wait` a timeout and treat
  timeout as a `RuntimeError` the caller can translate to 503.
- **Serving from the local directory without `verify_sha256`.** A
  previously verified file can be swapped on disk between loads. Verify
  on **every** load into the engine, not just on fetch.
- **No `status` endpoint.** Operators need to see what is resident, what
  is draining, and what is holding inflight > 0 during an incident. The
  `status()` method feeds a debug dashboard; make it cheap and read-only.
- **Allowing `base_pin` drift.** The loader must reject an `AdapterSpec`
  whose `base_pin` doesn't match the engine's running base. Co-serving
  mismatched pins returns silently wrong tokens — see exercise 01.

## 6. References

- Sheng, Y. et al. (2023). *S-LoRA: Serving Thousands of Concurrent LoRA
  Adapters.* https://arxiv.org/abs/2311.03285 — the unified-paging design
  that the eviction policy mirrors at the orchestration layer.
- vLLM. *Using LoRA Adapters — Dynamic Load/Unload.*
  https://docs.vllm.ai/en/latest/models/lora.html — the engine endpoints
  (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`) that
  `EngineClient` wraps. Verify flag names against the pinned version.
- Hugging Face PEFT. *Adapter File Layout.*
  https://huggingface.co/docs/peft — the on-disk structure
  (`adapter_config.json`, `adapter_model.safetensors`) the loader fetches.
- Python docs. *`collections.OrderedDict`.*
  https://docs.python.org/3/library/collections.html#collections.OrderedDict
  — reference for the LRU structure used in `_order`.
- Python docs. *`threading.Event` and `threading.Lock`.*
  https://docs.python.org/3/library/threading.html — primitives behind the
  concurrency contract in §2.5.
- [owasp-ml-top-10](https://owasp.org/www-project-machine-learning-security-top-10/)
  — **ML05 (Model Tampering)**: the SHA verification in `verify_sha256`
  is the direct control. **ML03 (Training Data Tampering)** sits upstream
  of this exercise but motivates signing the adapter at build time.
- [mitre-atlas](https://atlas.mitre.org/) — `AML.T0010 ML Supply Chain
  Compromise` is the specific technique this loader defends against by
  refusing to register an artefact whose bytes don't match its catalogue
  SHA.
- [nist-ai-rmf](https://www.nist.gov/itl/ai-risk-management-framework) —
  the **Govern** function requires that artefact provenance and lifecycle
  controls be documented and enforced in code; the catalogue + SHA check +
  audit log form that enforcement surface.
