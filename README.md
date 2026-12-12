# Cross-card synchronous BatchNorm coordinator

A small HTTP service that coordinates synchronous batch-normalisation across
data-parallel workers ("cards"). It accepts masked **validation slices**
`(x, t)` and **micro-batches** `(x, g)`, computes forward/backward statistics
over the union of everything pending, and applies updates only through an
atomic, validated **commit**.

The service has **zero runtime dependencies** (Node.js standard library only).

## Run

```bash
docker compose up --build          # http://localhost:8080
./scripts/smoke.sh                 # end-to-end check of the worked example
```

or directly:

```bash
npm start                          # node app/server.js
npm test                           # core + HTTP + performance suites
```

Configuration (environment variables):

| Variable | Default | Meaning |
| --- | --- | --- |
| `DIM` | `1` | Feature dimension `C`. |
| `EPS` | `1` | Positive `ε` in `sqrt(σ² + ε)`. |
| `ALPHA` | `0.5` | Momentum in `(0, 1]` for the running `m`, `v`. |
| `PORT` / `HOST` | `8080` / `0.0.0.0` | Listen address. |
| `MAX_PENDING_VALUES` | `400000` | Cap on stored `x` values across pending batches (memory guard; 413 when exceeded). |

Version 1 starts at `γ = 1`, `β = 0`, `m = 0`, `v = 1`. Inference always uses
the current version's `m, v` and **ignores pending steps** (they are "in
flight").

## Protocol

All bodies are JSON. Vectors may be a scalar when `DIM = 1`, otherwise arrays
of length `C`.

### Validation slices

```
POST   /v1/slices      {"id": "...", "x": ..., "t": ..., "mask": 0|1}
DELETE /v1/slices/:id
GET    /v1/slices
```

* `mask = 0` means the slice is withdrawn from validation: it contributes
  **nothing** to the loss.
* Re-posting an identical slice is idempotent (`duplicate: true`); posting a
  different body under the same id is `409 Conflict`.

### Micro-batches

```
POST   /v1/steps       {"id": "...", "items": [{"x": ..., "g": ..., "mask": 0|1}, ...]}
DELETE /v1/steps/:id
GET    /v1/steps
```

* `g` is the upstream gradient.
* `mask = 0` removes an item: it is excluded from the statistics and its `y`
  and `dx` are exactly `0`. Its payload is ignored entirely, so resending a
  masked item with different garbage is a retransmission, not a conflict.
* A retransmitted batch (same id, same valid content) is **counted once**
  (`duplicate: true`). A different body under a live id is `409`.
* Withdrawn batches no longer influence anything; the union is rebuilt from
  the canonical per-batch aggregates, so results match a from-scratch run
  exactly (up to 1e-12).
* Large batches may use the compact encoding instead of `items`:

  ```
  {"id": "...", "count": N,
   "x": "<base64 little-endian float64, N*C values>",
   "g": "<base64 little-endian float64, N*C values>",
   "masks": "<base64 uint8, N values, optional>"}
  ```

### Forward / backward

```
POST /v1/forward   {"step_id": "..."?, "include_items": true?}
```

Returns union statistics and, for each requested batch, `y` and `dx`:

```json
{
  "version": 1, "M": 3, "dim": 1,
  "mu": [3], "sigma2": [2.666...], "sigma": [1.9148...],
  "dgamma": [0], "dbeta": [1],
  "steps": [{"id": "1", "count": 2, "n_valid": 1,
             "items": [{"mask": 1, "y": [...], "dx": [...]},
                       {"mask": 0, "y": [0],  "dx": [0]}]}]
}
```

For the union of valid items, per channel:

```
μ  = mean(x)
σ² = (1/M) Σ (x - μ)²                  (biased, per the specification)
z  = (x - μ) / sqrt(σ² + ε)
y  = γ z + β
```

The backward pass differentiates `mean Σ y g`:

```
dγ = mean(y g)
dβ = mean(g)
dx = γ / (M sqrt(σ² + ε)) · (g - mean(g) - z mean(g z))
```

### Commit

```
POST /v1/commit   {"eta": ..., "delta": ..., "base_version": ...?}
```

The commit is **all-or-nothing** over every pending batch:

```
γ' = γ - η dγ
β' = β - η dβ
m' = (1 - α) m + α μ
v' = (1 - α) v + α σ² · M/(M - 1)          (unbiased)
```

It is **accepted** only if

* `η > 0`, `delta ≥ 0` (`base_version`, if given, matches the current version),
* `M ≥ 2` valid items, so the unbiased `M/(M-1)` factor is defined,
* the candidate state is finite, and
* the validation loss `L = mean ½‖y - t‖²` satisfies `L_new - L_old ≤ delta`.

Otherwise the commit is rejected (`committed: false` with a `reason`), the
previous version and every pending batch are preserved exactly. On acceptance
the version increments and all pending batches are cleared.

Failure reasons: `no_pending_steps`, `version_conflict`, `insufficient_items`,
`non_finite_state`, `non_finite_loss`, `loss_increase_exceeds_delta`.

### Inference

```
POST /v1/infer   {"x": ..., "mask": 0|1 | [..]?}
```

Uses only the committed `γ, β, m, v`; a `0` mask yields exactly `0`.

### Misc

```
GET  /healthz        {"ok": true, "version": N}
GET  /v1/state       γ, β, m, v, pending ids, loss, counters
POST /v1/reset       back to version 1, empty state
GET  /v1/loss        current validation loss
```

Mutating calls are serialised, so a commit can never be observed half-applied.

## Numerical contract

The specification requires that rearranging, splitting/merging or re-ordering
batches, changing masks, or translating every `x` by `±1e9` changes `σ²`, `y`
and the gradients by at most `1e-9` (withdrawals by at most `1e-12`).

How this is achieved:

* Every reduction is **correctly rounded** (a port of `math.fsum`, Shewchuk's
  algorithm with the round-half-to-even fix-up), so a sum does not depend on
  the order of its terms.
* Each batch is aggregated relative to its own first item using **error-free
  two-sums**, and equals the exact double-double sum of `(x - shift)`,
  `(x - shift)²`, `g` and `g (x - shift)`.
* Batch aggregates are combined in **double-double** (≈106 bits) relative to a
  coordinator reference that is always one of the pending data values.
  Withdrawing a batch rebuilds the union from the stored per-batch aggregates
  rather than subtracting, so no residue is left behind.
* The running mean `m` is kept in double-double, keeping `(x - m)` accurate
  near `1e9` for inference and the loss.

For inputs that are exactly representable after translation, the statistics
and outputs are **bit-identical** under `x → x ± 1e9`. For values whose
translation itself rounds (e.g. arbitrary reals near `1e9`), the residual is
at the level of the input rounding, and the gradients stay within `1e-9`
relative.

## Performance

`σ²`, `y`, `dx` and the commit are computed from fixed-size per-channel
accumulators, so their cost is `O(C)` per call and does not grow with the
number of pending batches or values. Writing a batch costs `O(batch size)`;
withdrawing one rebuilds the union in `O(#steps · C)`.

Measured on this machine (C = 64, 400 batches, 160k values):

| Metric | Value |
| --- | --- |
| statistics evaluation | ≈ 0.1 ms (same at 1.6M pending values) |
| commit | ≈ 1 ms |
| write throughput | ≈ 0.5–0.8 µs per value |
| peak RSS | ≈ 60 MiB (inside the 64 MiB budget) |

The default `MAX_PENDING_VALUES = 400000` covers the specified 160k-value
case while keeping data memory bounded; batches beyond it are rejected with
`413` rather than growing without limit. `tests/perf.test.js` asserts the flat
scaling and the memory ceiling.

## Layout

```
app/numerics.js   correctly rounded summation (Fsum)
app/dd.js         double-double primitives
app/bn.js         coordinator core (no I/O)
app/codec.js      base64 typed-array helpers
app/server.js     HTTP service
tests/            core, API and performance suites
bench/mem.js      standalone memory/latency benchmark
```
