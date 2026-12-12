'use strict';
/*
 * Cross-card synchronous batch-norm coordinator.
 *
 * Numeric conventions
 * -------------------
 * Statistics are taken over the union of the *valid* (mask = 1) items of all
 * pending micro-batches, per channel c:
 *
 *   mu_c     = mean_i x_ic
 *   sigma2_c = (1/M) sum_i (x_ic - mu_c)^2            (biased)
 *   z_ic     = (x_ic - mu_c) / sqrt(sigma2_c + eps)
 *   y_ic     = gamma_c * z_ic + beta_c
 *
 * The pseudo-loss differentiated by the backward pass is
 *   L = mean_i sum_c y_ic g_ic, giving
 *   dgamma_c = mean_i y_ic g_ic
 *   dbeta_c  = mean_i g_ic
 *   dx_ic    = gamma_c / (M sqrt(sigma2_c + eps)) *
 *              (g_ic - mean_j g_jc - z_ic mean_j g_jc z_jc)
 *
 * A commit with step size eta applies
 *   gamma' = gamma - eta dgamma
 *   beta'  = beta  - eta dbeta
 *   m'     = (1 - alpha) m + alpha mu
 *   v'     = (1 - alpha) v + alpha sigma2 M/(M-1)      (unbiased)
 *
 * Precision strategy
 * ------------------
 * Each micro-batch stores, per channel and relative to its own shift (the
 * first valid x of the batch), correctly rounded sums of
 *   (x - shift), (x - shift)^2, g, g (x - shift).
 * Shift-relative values are computed with error-free two-sums, so they keep
 * their low bits even for |x| ~ 1e9.  Contributions are merged into the union
 * in double-double (about 106 bits) relative to a coordinator reference that
 * is always one of the pending data values.  As a result:
 *   - splitting / merging / reordering micro-batches does not change the
 *     statistics beyond a few 1e-15 relative (accumulation order only),
 *   - translating every x by a constant leaves every quantity bit-identical,
 *   - masked-out items never influence any result.
 * Statistics are maintained incrementally, so their cost is O(dim) per call
 * regardless of how many values are pending.
 */

const crypto = require('crypto');
const { Fsum } = require('./numerics');
const dd = require('./dd');

const DEFAULT_DIM = 1;
// Cap on stored x-values (doubles) across pending micro-batches.  Each x is
// stored once, so this bounds data memory at ~8 * maxPendingValues bytes on
// top of the fixed-size aggregates.
const DEFAULT_MAX_PENDING_VALUES = 400000;

class ValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ValidationError';
    this.statusCode = 400;
    this.code = 'invalid_request';
  }
}

class ConflictError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ConflictError';
    this.statusCode = 409;
    this.code = 'conflict';
  }
}

class LimitError extends Error {
  constructor(message) {
    super(message);
    this.name = 'LimitError';
    this.statusCode = 413;
    this.code = 'limit_exceeded';
  }
}

function isFiniteNumber(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function normalizeId(id) {
  if (typeof id === 'number' && Number.isFinite(id)) return String(id);
  if (typeof id === 'string' && id.length > 0) return id;
  throw new ValidationError('id must be a non-empty string');
}

function normalizeMask(mask, what) {
  if (mask === undefined || mask === null) return 1;
  if (mask === true) return 1;
  if (mask === false) return 0;
  if (mask === 0 || mask === 1) return mask;
  throw new ValidationError(`${what}: mask must be 0 or 1`);
}

function normalizeVector(value, dim, what) {
  let src;
  if (typeof value === 'number') {
    if (dim !== 1) throw new ValidationError(`${what}: expected ${dim} values, got a scalar`);
    src = [value];
  } else if (Array.isArray(value) || ArrayBuffer.isView(value)) {
    src = value;
  } else {
    throw new ValidationError(`${what}: expected an array of ${dim} numbers`);
  }
  if (src.length !== dim) {
    throw new ValidationError(`${what}: expected ${dim} values, got ${src.length}`);
  }
  const out = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    const v = src[i];
    if (!isFiniteNumber(v)) {
      throw new ValidationError(`${what}[${i}]: expected a finite number`);
    }
    out[i] = v;
  }
  return out;
}

function vectorToArray(v) {
  return Array.from(v);
}

/** x - (hi + lo), accurate far below one ulp even for |x| ~ 1e9. */
function centered(x, hi, lo) {
  const s = dd.twoSum(x, -hi);
  return s[0] - lo + s[1];
}

function zeros(n) {
  return new Float64Array(n);
}

/**
 * Per-channel double-double sums of quantities relative to `ref`.
 * Only ~8 (dim) numbers are kept, so statistics are O(dim).
 */
class Accumulators {
  constructor(dim) {
    this.dim = dim;
    this.N = 0; // number of valid items in the union
    this.ref = zeros(dim); // reference value per channel (one pending x)
    this.refSet = false;
    this.xH = zeros(dim); // sum (x - ref)
    this.xL = zeros(dim);
    this.xxH = zeros(dim); // sum (x - ref)^2
    this.xxL = zeros(dim);
    this.gH = zeros(dim); // sum g
    this.gL = zeros(dim);
    this.gxH = zeros(dim); // sum g (x - ref)
    this.gxL = zeros(dim);
  }

  clear() {
    this.N = 0;
    this.refSet = false;
    for (const a of [this.ref, this.xH, this.xL, this.xxH, this.xxL, this.gH, this.gL, this.gxH, this.gxL]) {
      a.fill(0);
    }
  }

  /** c += sign * contribution; contrib.sums is relative to this.ref. */
  add(contrib, sign) {
    const s = contrib.sums;
    const d = this.dim;
    for (let c = 0; c < d; c++) {
      const o = c * 8;
      const sg = sign > 0 ? 1 : -1;
      let t = dd.add([this.xH[c], this.xL[c]], [sg * s[o], sg * s[o + 1]]);
      this.xH[c] = t[0];
      this.xL[c] = t[1];
      t = dd.add([this.xxH[c], this.xxL[c]], [sg * s[o + 2], sg * s[o + 3]]);
      this.xxH[c] = t[0];
      this.xxL[c] = t[1];
      t = dd.add([this.gH[c], this.gL[c]], [sg * s[o + 4], sg * s[o + 5]]);
      this.gH[c] = t[0];
      this.gL[c] = t[1];
      t = dd.add([this.gxH[c],this.gxL[c]],[sg * s[o + 6], sg * s[o + 7]]);
      this.gxH[c] = t[0];
      this.gxL[c] = t[1];
    }
    this.N += sign * contrib.n;
  }
}

/**
 * Local (shift-relative) aggregate of one micro-batch, in double-double.
 * Translation invariant and independent of grouping.  Stored as flat typed
 * arrays: [sxH, sxL, sxxH, sxxL, sgH, sgL, sgxH, sgxL], 8 * dim doubles.
 */
function localAggregate(xs, gs, masks, count, dim) {
  const shift = zeros(dim);
  const seen = new Uint8Array(dim);
  let n = 0;
  for (let i = 0; i < count; i++) {
    if (masks[i] !== 1) continue;
    n++;
    for (let c = 0; c < dim; c++) {
      if (seen[c] === 0) {
        shift[c] = xs[i * dim + c];
        seen[c] = 1;
      }
    }
  }

  const sums = zeros(8 * dim);
  if (n === 0) return { n, shift, sums };

  const fHi = new Fsum(count + 1);
  const fLo = new Fsum(count + 1);
  const fH2 = new Fsum(count + 1);
  const fHL = new Fsum(count + 1);
  const fL2 = new Fsum(count + 1);
  const fG = new Fsum(count + 1);
  const fGH = new Fsum(count + 1);
  const fGL = new Fsum(count + 1);

  for (let c = 0; c < dim; c++) {
    fHi.reset();
    fLo.reset();
    fH2.reset();
    fHL.reset();
    fL2.reset();
    fG.reset();
    fGH.reset();
    fGL.reset();
    for (let i = 0; i < count; i++) {
      if (masks[i] !== 1) continue;
      const pair = dd.twoSum(xs[i * dim + c], -shift[c]);
      const hi = pair[0];
      const lo = pair[1];
      const g = gs[i * dim + c];
      fHi.add(hi);
      fLo.add(lo);
      fH2.add(hi * hi);
      fHL.add(hi * lo);
      fL2.add(lo * lo);
      fG.add(g);
      fGH.add(g * hi);
      fGL.add(g * lo);
    }
    const sx = dd.add(fHi.dd(), fLo.dd());
    const sxx = dd.add(fH2.dd(), dd.add(dd.mulNumber(fHL.dd(), 2), fL2.dd()));
    const sg = fG.dd();
    const sgx = dd.add(fGH.dd(), fGL.dd());
    const o = c * 8;
    sums[o] = sx[0];
    sums[o + 1] = sx[1];
    sums[o + 2] = sxx[0];
    sums[o + 3] = sxx[1];
    sums[o + 4] = sg[0];
    sums[o + 5] = sg[1];
    sums[o + 6] = sgx[0];
    sums[o + 7] = sgx[1];
  }

  return { n, shift, sums };
}

/**
 * Convert a local aggregate to a flat contribution relative to `ref`:
 * [xH, xL, xxH, xxL, gH, gL, gxH, gxL] per channel.
 */
function contributionOf(local, dim, ref) {
  const out = zeros(8 * dim);
  if (local.n === 0) return { n: local.n, sums: out };
  const s = local.sums;
  for (let c = 0; c < dim; c++) {
    const o = c * 8;
    const off = local.shift[c] - ref[c]; // shift relative to ref
    const n = local.n;
    const sx = [s[o], s[o + 1]];
    const sxx = [s[o + 2], s[o + 3]];
    const sg = [s[o + 4], s[o + 5]];
    const sgx = [s[o + 6], s[o + 7]];
    // cx = sx + n*off
    const cx = dd.add(sx, dd.fromNumber(n * off));
    // cxx = sxx + 2*off*sx + n*off^2
    const cxx = dd.add(sxx, dd.add(dd.mulNumber(sx, 2 * off), dd.fromNumber(n * off * off)));
    const cg = sg;
    const cgx = dd.add(sgx, dd.mulNumber(sg, off));
    out[o] = cx[0];
    out[o + 1] = cx[1];
    out[o + 2] = cxx[0];
    out[o + 3] = cxx[1];
    out[o + 4] = cg[0];
    out[o + 5] = cg[1];
    out[o + 6] = cgx[0];
    out[o + 7] = cgx[1];
  }
  return { n: local.n, sums: out };
}

class Coordinator {
  /**
   * @param {{dim?:number, eps?:number, alpha?:number, maxPendingValues?:number}} [options]
   */
  constructor(options = {}) {
    const dim = options.dim === undefined ? DEFAULT_DIM : options.dim;
    const eps = options.eps === undefined ? 1 : options.eps;
    const alpha = options.alpha === undefined ? 0.5 : options.alpha;

    if (!Number.isInteger(dim) || dim < 1) {
      throw new ValidationError('dim must be a positive integer');
    }
    if (!isFiniteNumber(eps) || eps <= 0) {
      throw new ValidationError('eps must be a positive finite number');
    }
    if (!isFiniteNumber(alpha) || alpha <= 0 || alpha > 1) {
      throw new ValidationError('alpha must be in (0, 1]');
    }

    this.dim = dim;
    this.eps = eps;
    this.alpha = alpha;
    this.maxPendingValues =
      options.maxPendingValues === undefined
        ? DEFAULT_MAX_PENDING_VALUES
        : options.maxPendingValues;

    this._init();
  }

  _init() {
    this.version = 1;
    this.gamma = new Float64Array(this.dim).fill(1);
    this.beta = new Float64Array(this.dim);
    this.mH = new Float64Array(this.dim);
    this.mL = new Float64Array(this.dim);
    this.v = new Float64Array(this.dim).fill(1);

    this.steps = new Map();
    this.slices = new Map();
    this.committed = new Map();
    this.commits = 0;
    this._pendingValues = 0;
    this._acc = new Accumulators(this.dim);
    this._anchorId = null;
    this._rev = 0;
    this._stats = null;
  }

  _bump() {
    this._rev += 1;
    this._stats = null;
  }

  // ---------------------------------------------------------------- slices

  writeSlice(input) {
    if (!input || typeof input !== 'object') {
      throw new ValidationError('slice must be an object');
    }
    const id = normalizeId(input.id);
    const x = normalizeVector(input.x, this.dim, `slice ${id} x`);
    const t = normalizeVector(input.t, this.dim, `slice ${id} t`);
    const mask = normalizeMask(input.mask, `slice ${id}`);
    const hash = hashOf({ x: Array.from(x), t: Array.from(t), mask });

    const existing = this.slices.get(id);
    if (existing) {
      if (existing.hash !== hash) {
        throw new ConflictError(`slice ${id} already exists with different content`);
      }
      return { id, duplicate: true, mask };
    }
    this.slices.set(id, { id, x, t, mask, hash });
    return { id, duplicate: false, mask };
  }

  withdrawSlice(id) {
    normalizeId(id);
    return { id, withdrawn: this.slices.delete(id) };
  }

  listSlices() {
    return Array.from(this.slices.values()).map((s) => ({
      id: s.id,
      mask: s.mask,
      x: vectorToArray(s.x),
      t: vectorToArray(s.t),
    }));
  }

  // ----------------------------------------------------------------- steps

  writeStep(input) {
    if (!input || typeof input !== 'object') {
      throw new ValidationError('step must be an object');
    }
    const id = normalizeId(input.id);
    let rawItems = input.items;
    if (rawItems === undefined && input.x !== undefined && input.g !== undefined) {
      rawItems = [{ x: input.x, g: input.g, mask: input.mask }];
    }
    if (!Array.isArray(rawItems) || rawItems.length === 0) {
      throw new ValidationError(`step ${id}: items must be a non-empty array`);
    }

    const dim = this.dim;
    const count = rawItems.length;

    if (this.committed.has(id) || this.steps.has(id)) {
      // Validate and fingerprint once, then compare.
      const { normalized, hash } = normalizeItems(rawItems, dim, id);
      if (this.committed.has(id)) {
        if (this.committed.get(id) !== hash) {
          throw new ConflictError(`step ${id} was already committed with different content`);
        }
        return { id, duplicate: true, committed: true };
      }
      const existing = this.steps.get(id);
      if (existing.hash !== hash) {
        throw new ConflictError(`step ${id} already exists with different content`);
      }
      return { id, duplicate: true, committed: false };
    }

    if (this._pendingValues + count * dim > this.maxPendingValues) {
      throw new LimitError(
        `pending limit exceeded (${this._pendingValues + count * dim} > ${this.maxPendingValues})`,
      );
    }

    const { normalized, hash } = normalizeItems(rawItems, dim, id);
    const local = localAggregate(normalized.xs, normalized.gs, normalized.masks, count, dim);
    const step = {
      id,
      count,
      dim,
      xs: normalized.xs,
      gs: normalized.gs,
      masks: normalized.masks,
      local,
      hash,
    };

    if (local.n > 0) {
      if (this._acc.N === 0) {
        this._acc.ref.set(local.shift);
        this._acc.refSet = true;
        this._anchorId = id;
      }
      this._acc.add(contributionOf(local, dim, this._acc.ref), +1);
    }

    this.steps.set(id, step);
    this._pendingValues += count * dim;
    this._bump();
    return { id, duplicate: false, committed: false };
  }

  withdrawStep(id) {
    normalizeId(id);
    const step = this.steps.get(id);
    if (!step) {
      if (this.committed.has(id)) {
        return { id, withdrawn: false, reason: 'already_committed' };
      }
      return { id, withdrawn: false, reason: 'not_found' };
    }
    this.steps.delete(id);
    this._pendingValues -= step.count * this.dim;

    // Rebuild the union from the remaining per-step aggregates.  This is
    // O(steps * dim), exact w.r.t. the canonical locals, and avoids any
    // residual error when a batch with very large values is removed.
    this._rebuild();
    this._bump();
    return { id, withdrawn: true, reason: null };
  }

  _rebuild() {
    const dim = this.dim;
    this._acc.clear();
    this._anchorId = null;
    let anchor = null;
    for (const step of this.steps.values()) {
      if (step.local.n > 0) {
        anchor = step;
        break;
      }
    }
    if (!anchor) return;
    this._acc.ref.set(anchor.local.shift);
    this._acc.refSet = true;
    this._anchorId = anchor.id;
    for (const step of this.steps.values()) {
      if (step.local.n > 0) {
        this._acc.add(contributionOf(step.local, dim, this._acc.ref), +1);
      }
    }
  }

  listSteps() {
    const dim = this.dim;
    return Array.from(this.steps.values()).map((s) => {
      const items = new Array(s.count);
      for (let i = 0; i < s.count; i++) {
        const x = new Array(dim);
        const g = new Array(dim);
        for (let c = 0; c < dim; c++) {
          x[c] = s.xs[i * dim + c];
          g[c] = s.gs[i * dim + c];
        }
        items[i] = { x, g, mask: s.masks[i] };
      }
      return { id: s.id, items };
    });
  }

  // -------------------------------------------------------------- analysis

  /** Union statistics from the double-double accumulators (O(dim)). */
  _statsNow() {
    if (this._stats && this._stats.rev === this._rev) return this._stats;
    const dim = this.dim;
    const acc = this._acc;
    const N = acc.N;

    const muH = zeros(dim); // absolute mean
    const muL = zeros(dim);
    const muRelH = zeros(dim); // mean - ref
    const muRelL = zeros(dim);
    const sigma2 = zeros(dim);
    const sigma = zeros(dim);
    const gbar = zeros(dim);
    const gzbar = zeros(dim);
    const dgamma = zeros(dim);
    const dbeta = zeros(dim);

    if (N > 0) {
      for (let c = 0; c < dim; c++) {
        const ax = [acc.xH[c], acc.xL[c]];
        const axx = [acc.xxH[c], acc.xxL[c]];
        const ag = [acc.gH[c], acc.gL[c]];
        const agx = [acc.gxH[c], acc.gxL[c]];

        const muRel = dd.divNumber(ax, N);
        muRelH[c] = muRel[0];
        muRelL[c] = muRel[1];

        const meanXX = dd.divNumber(axx, N);
        let variance = dd.toNumber(dd.sub(meanXX, dd.mul(muRel, muRel)));
        if (variance < 0) variance = 0;
        sigma2[c] = variance;
        sigma[c] = Math.sqrt(variance + this.eps);

        const mu = dd.addNumber(muRel, acc.ref[c]);
        muH[c] = mu[0];
        muL[c] = mu[1];

        const gb = dd.divNumber(ag, N);
        gbar[c] = dd.toNumber(gb);

        // sum_j g_j z_j = (sum g (x - mu)) / sigma = (agx - muRel*ag) / (N sigma)
        const gzsum = dd.sub(agx, dd.mul(muRel, ag));
        gzbar[c] = dd.toNumber(dd.divNumber(gzsum, N)) / sigma[c];

        dgamma[c] = this.gamma[c] * gzbar[c] + this.beta[c] * gbar[c];
        dbeta[c] = gbar[c];
      }
    }

    this._stats = {
      rev: this._rev,
      M: N,
      muH,
      muL,
      muRelH,
      muRelL,
      sigma2,
      sigma,
      gbar,
      gzbar,
      dgamma,
      dbeta,
    };
    return this._stats;
  }

  /**
   * Immutable snapshot for a streaming forward response.
   *
   * The returned plan pins the version, the union statistics and the exact
   * ordered list of steps (and their storage) at the moment of the call, so
   * an HTTP handler can serialise y/dx incrementally while concurrent writes
   * or withdrawals mutate the coordinator.  No per-item output is allocated
   * here: the caller walks `plan.steps[i].step` and computes each item with
   * `plan.item(i, j)` on demand.
   */
  forwardPlan(options = {}) {
    const stats = this._statsNow();
    const only = options.stepId !== undefined ? normalizeId(options.stepId) : null;
    const includeItems =
      options.includeItems !== undefined ? options.includeItems : only !== null;
    if (only !== null && !this.steps.has(only)) {
      throw new ValidationError(`step ${only} not found`);
    }
    if (includeItems && only === null && this._pendingValues > this.maxPendingValues) {
      throw new LimitError(
        `full forward would return ${this._pendingValues} values; request a single step_id instead`,
      );
    }
    const version = this.version;
    const dim = this.dim;
    const gamma = this.gamma;
    const beta = this.beta;
    const steps = [];
    for (const step of this.steps.values()) {
      if (only !== null && step.id !== only) continue;
      steps.push({
        id: step.id,
        count: step.count,
        n_valid: step.local.n,
        step,
      });
    }

    const y = new Float64Array(dim);
    const dx = new Float64Array(dim);

    /** Compute one item's y/dx into the given output vectors (reused). */
    function item(step, i, outY, outDx) {
      const mask = step.masks[i];
      if (mask === 0 || stats.M === 0) {
        outY.fill(0);
        outDx.fill(0);
        return mask;
      }
      for (let c = 0; c < dim; c++) {
        const x = step.xs[i * dim + c];
        const g = step.gs[i * dim + c];
        const xc = centered(x, stats.muH[c], stats.muL[c]);
        const z = xc / stats.sigma[c];
        outY[c] = gamma[c] * z + beta[c];
        outDx[c] = (gamma[c] / (stats.M * stats.sigma[c])) * (g - stats.gbar[c] - z * stats.gzbar[c]);
      }
      return mask;
    }

    return {
      version,
      M: stats.M,
      dim,
      includeItems,
      // Union summary, materialised once (O(dim)).
      mu: Array.from(stats.muH, (h, c) => h + stats.muL[c]),
      sigma2: vectorToArray(stats.sigma2),
      sigma: vectorToArray(stats.sigma),
      dgamma: vectorToArray(stats.dgamma),
      dbeta: vectorToArray(stats.dbeta),
      steps,
      scratchY: y,
      scratchDx: dx,
      item,
    };
  }

  /**
   * Forward/backward over pending steps.  With `stepId`, only that batch's
   * y/dx are produced (memory O(size of that batch)).  Without it, every
   * pending step's y/dx plus the union summary is returned.
   */
  forward(options = {}) {
    const stats = this._statsNow();
    const dim = this.dim;
    const M = stats.M;
    const only = options.stepId !== undefined ? normalizeId(options.stepId) : null;
    // Per-item outputs default to a single requested batch; a full dump of
    // every pending batch must be asked for explicitly and is bounded by the
    // memory cap so it cannot blow the footprint.
    const includeItems =
      options.includeItems !== undefined ? options.includeItems : only !== null;
    if (only !== null && !this.steps.has(only)) {
      throw new ValidationError(`step ${only} not found`);
    }
    if (includeItems && only === null && this._pendingValues > this.maxPendingValues) {
      throw new LimitError(
        `full forward would return ${this._pendingValues} values; request a single step_id instead`,
      );
    }

    const stepsOut = [];
    for (const step of this.steps.values()) {
      if (only !== null && step.id !== only) continue;
      let items = null;
      if (includeItems) {
        items = new Array(step.count);
        for (let i = 0; i < step.count; i++) {
          const y = new Array(dim);
          const dx = new Array(dim);
          if (step.masks[i] === 0 || M === 0) {
            for (let c = 0; c < dim; c++) {
              y[c] = 0;
              dx[c] = 0;
            }
          } else {
            for (let c = 0; c < dim; c++) {
              const x = step.xs[i * dim + c];
              const g = step.gs[i * dim + c];
              const xc = centered(x, stats.muH[c], stats.muL[c]);
              const z = xc / stats.sigma[c];
              y[c] = this.gamma[c] * z + this.beta[c];
              dx[c] =
                (this.gamma[c] / (M * stats.sigma[c])) *
                (g - stats.gbar[c] - z * stats.gzbar[c]);
            }
          }
          items[i] = { mask: step.masks[i], y, dx };
        }
      }
      stepsOut.push({ id: step.id, count: step.count, n_valid: step.local.n, items });
    }

    return {
      version: this.version,
      M,
      dim,
      mu: Array.from(stats.muH, (h, c) => h + stats.muL[c]),
      sigma2: vectorToArray(stats.sigma2),
      sigma: vectorToArray(stats.sigma),
      dgamma: vectorToArray(stats.dgamma),
      dbeta: vectorToArray(stats.dbeta),
      steps: stepsOut,
    };
  }

  // ----------------------------------------------------------- validation

  /** Mean 0.5 * ||y - t||^2 over all valid validation slices. */
  _loss(gamma, beta, mH, mL, v) {
    let count = 0;
    for (const slice of this.slices.values()) {
      if (slice.mask !== 0) count += this.dim;
    }
    if (count === 0) return 0;

    const fs = new Fsum(count);
    const dim = this.dim;
    for (const slice of this.slices.values()) {
      if (slice.mask === 0) continue;
      for (let c = 0; c < dim; c++) {
        const sd = Math.sqrt(v[c] + this.eps);
        const xc = centered(slice.x[c], mH[c], mL[c]);
        const y = gamma[c] * (xc / sd) + beta[c];
        const diff = y - slice.t[c];
        const term = 0.5 * diff * diff;
        if (!Number.isFinite(term)) return Infinity;
        fs.add(term);
      }
    }
    return fs.value() / count;
  }

  loss() {
    return this._loss(this.gamma, this.beta, this.mH, this.mL, this.v);
  }

  // ---------------------------------------------------------------- commit

  /**
   * Commit every pending step atomically.
   *
   * @param {{eta:number, delta:number, baseVersion?:number, base_version?:number}} request
   */
  commit(request = {}) {
    const eta = request.eta;
    const delta = request.delta;
    const baseVersion =
      request.baseVersion !== undefined ? request.baseVersion : request.base_version;

    if (!isFiniteNumber(eta) || eta <= 0) {
      throw new ValidationError('eta must be a positive finite number');
    }
    if (!isFiniteNumber(delta) || delta < 0) {
      throw new ValidationError('delta must be a non-negative finite number');
    }
    if (baseVersion !== undefined && baseVersion !== null) {
      if (!Number.isInteger(baseVersion) || baseVersion < 1) {
        throw new ValidationError('base_version must be a positive integer');
      }
    }

    const pendingIds = Array.from(this.steps.keys());
    const stats = this._statsNow();
    const M = stats.M;

    const lossBefore = this._loss(this.gamma, this.beta, this.mH, this.mL, this.v);
    const reject = (reason, extra = {}) => ({
      committed: false,
      accepted: false,
      reason,
      version: this.version,
      M,
      loss_before: lossBefore,
      loss: lossBefore,
      ...extra,
    });

    if (pendingIds.length === 0) return reject('no_pending_steps');
    if (baseVersion !== undefined && baseVersion !== null && baseVersion !== this.version) {
      return reject('version_conflict', { expected_version: this.version });
    }
    // The unbiased running variance requires at least two valid items.
    if (M < 2) return reject('insufficient_items', { required_M: 2 });

    const dim = this.dim;
    const gammaC = new Float64Array(dim);
    const betaC = new Float64Array(dim);
    const mHc = new Float64Array(dim);
    const mLc = new Float64Array(dim);
    const vC = new Float64Array(dim);
    const shrink = 1 - this.alpha;
    const unbias = M / (M - 1);

    for (let c = 0; c < dim; c++) {
      gammaC[c] = this.gamma[c] - eta * stats.dgamma[c];
      betaC[c] = this.beta[c] - eta * stats.dbeta[c];
      const mu = [stats.muH[c], stats.muL[c]];
      const newM = dd.addNumber(dd.mulNumber([this.mH[c], this.mL[c]], shrink), this.alpha * mu[0]);
      // add alpha*muL as a small correction
      const withLo = dd.addNumber(newM, this.alpha * mu[1]);
      mHc[c] = withLo[0];
      mLc[c] = withLo[1];
      vC[c] = shrink * this.v[c] + this.alpha * (stats.sigma2[c] * unbias);
      if (
        !Number.isFinite(gammaC[c]) ||
        !Number.isFinite(betaC[c]) ||
        !Number.isFinite(mHc[c]) ||
        !Number.isFinite(mLc[c]) ||
        !Number.isFinite(vC[c])
      ) {
        return reject('non_finite_state');
      }
    }

    const lossAfter = this._loss(gammaC, betaC, mHc, mLc, vC);
    if (!Number.isFinite(lossAfter)) {
      return reject('non_finite_loss', { loss_after: lossAfter, loss: lossAfter });
    }
    const increase = lossAfter - lossBefore;
    if (increase > delta) {
      return reject('loss_increase_exceeds_delta', {
        loss_after: lossAfter,
        loss: lossAfter,
        loss_increase: increase,
        delta,
      });
    }

    // Accept: publish the new version and clear all pending steps atomically.
    const cleared = pendingIds.map((id) => ({ id, hash: this.steps.get(id).hash }));
    this.gamma = gammaC;
    this.beta = betaC;
    this.mH = mHc;
    this.mL = mLc;
    this.v = vC;
    this.version += 1;
    this.commits += 1;
    for (const entry of cleared) this.committed.set(entry.id, entry.hash);
    this.steps.clear();
    this._pendingValues = 0;
    this._acc.clear();
    this._anchorId = null;
    this._bump();

    return {
      committed: true,
      accepted: true,
      reason: null,
      version: this.version,
      M,
      loss_before: lossBefore,
      loss_after: lossAfter,
      loss: lossAfter,
      loss_increase: increase,
      delta,
      eta,
      gamma: vectorToArray(this.gamma),
      beta: vectorToArray(this.beta),
      m: Array.from(this.mH, (h, c) => h + this.mL[c]),
      v: vectorToArray(this.v),
      cleared_steps: pendingIds,
    };
  }

  // ------------------------------------------------------------- inference

  /**
   * Inference uses the current version's running statistics (m, v) and
   * ignores pending steps entirely.  A 0 mask yields an exact zero output.
   */
  infer(example = {}) {
    const x = normalizeVector(example.x, this.dim, 'infer x');
    const perChannel =
      Array.isArray(example.mask) || ArrayBuffer.isView(example.mask) ? example.mask : null;
    if (perChannel && perChannel.length !== this.dim) {
      throw new ValidationError(`infer mask: expected ${this.dim} values`);
    }
    const globalMask = perChannel ? 1 : normalizeMask(example.mask, 'infer');
    if (globalMask === 0) {
      return { version: this.version, y: new Array(this.dim).fill(0) };
    }
    const y = new Array(this.dim);
    for (let c = 0; c < this.dim; c++) {
      if (perChannel && normalizeMask(perChannel[c], `infer mask[${c}]`) === 0) {
        y[c] = 0;
        continue;
      }
      const sd = Math.sqrt(this.v[c] + this.eps);
      const xc = centered(x[c], this.mH[c], this.mL[c]);
      y[c] = this.gamma[c] * (xc / sd) + this.beta[c];
    }
    return { version: this.version, y };
  }

  // ----------------------------------------------------------------- state

  state() {
    return {
      version: this.version,
      dim: this.dim,
      eps: this.eps,
      alpha: this.alpha,
      gamma: vectorToArray(this.gamma),
      beta: vectorToArray(this.beta),
      m: Array.from(this.mH, (h, c) => h + this.mL[c]),
      v: vectorToArray(this.v),
      pending_steps: Array.from(this.steps.keys()),
      slices: Array.from(this.slices.keys()),
      committed_steps: this.committed.size,
      commits: this.commits,
      loss: this.loss(),
      pending_values: this._pendingValues,
      pending_valid: this._acc.N,
    };
  }

  reset() {
    this._init();
    return this.state();
  }
}

/**
 * Validate a batch's items and return flat arrays plus a content fingerprint.
 * Masked items are ignored entirely: their payloads are blanked so resending
 * a masked entry with different garbage is a retransmission, not a conflict.
 */
function normalizeItems(rawItems, dim, id) {
  const count = rawItems.length;
  const xs = new Float64Array(count * dim);
  const gs = new Float64Array(count * dim);
  const masks = new Uint8Array(count);

  for (let i = 0; i < count; i++) {
    const item = rawItems[i];
    if (!item || typeof item !== 'object') {
      throw new ValidationError(`step ${id} item ${i} must be an object`);
    }
    const x = normalizeVector(item.x, dim, `step ${id} item ${i} x`);
    const g = normalizeVector(item.g, dim, `step ${id} item ${i} g`);
    const mask = normalizeMask(item.mask, `step ${id} item ${i}`);
    if (mask === 1) {
      xs.set(x, i * dim);
      gs.set(g, i * dim);
    }
    masks[i] = mask;
  }

  return { normalized: { xs, gs, masks }, hash: hashStep(xs, gs, masks, count, dim) };
}

function hashStep(xs, gs, masks, count, dim) {
  const h = crypto.createHash('sha256');
  const head = new Uint8Array(12);
  head[0] = count & 0xff;
  head[1] = (count >>> 8) & 0xff;
  head[2] = (count >>> 16) & 0xff;
  head[3] = (count >>> 24) & 0xff;
  head[4] = dim & 0xff;
  head[5] = (dim >>> 8) & 0xff;
  h.update(head);
  h.update(Buffer.from(masks.buffer, masks.byteOffset, masks.byteLength));
  h.update(Buffer.from(xs.buffer, xs.byteOffset, xs.byteLength));
  h.update(Buffer.from(gs.buffer, gs.byteOffset, gs.byteLength));
  return h.digest('hex');
}

function hashOf(value) {
  return crypto.createHash('sha256').update(JSON.stringify(value)).digest('hex');
}

module.exports = {
  Coordinator,
  ValidationError,
  ConflictError,
  LimitError,
  centered,
  normalizeId,
};
