'use strict';
/*
 * Exact (correctly rounded) floating point summation.
 *
 * Every reduction in the coordinator goes through fsum().  A correctly rounded
 * sum is independent of the order in which its terms are added, which is what
 * makes statistics bit-for-bit identical when the same items are
 *   - split into different micro-batches, or merged, or re-ordered,
 *   - masked in/out,
 *   - withdrawn and recomputed.
 *
 * The algorithm is a faithful port of CPython's math.fsum (Shewchuk's
 * expansion plus the round-half-to-even fix-up), so results match Python's
 * math.fsum exactly.
 */

/**
 * Streaming correctly-rounded summation with a reusable partials buffer.
 * Capacity must be at least the number of terms that will be added; the
 * expansion never needs more partials than terms.
 */
class Fsum {
  constructor(capacity) {
    this.p = new Float64Array(Math.max(4, capacity) + 2);
    this.n = 0;
  }

  reset() {
    this.n = 0;
  }

  /** Add one finite double. */
  add(x) {
    const p = this.p;
    let plen = this.n;
    let i = 0;
    for (let j = 0; j < plen; j++) {
      let y = p[j];
      // Keep |x| >= |y| so the error term has the sign we expect.
      if (Math.abs(x) < Math.abs(y)) {
        const t = x;
        x = y;
        y = t;
      }
      const hi = x + y;
      const lo = y - (hi - x); // exact rounding error of x + y
      if (lo !== 0) p[i++] = lo;
      x = hi;
    }
    p[i] = x;
    this.n = i + 1;
  }

  /** Correctly rounded sum of the terms added since reset(). */
  value() {
    const p = this.p;
    let m = this.n - 1;
    let hi = this.n > 0 ? p[m] : 0;
    let lo = 0;
    while (m > 0) {
      const x = hi;
      const y = p[m - 1];
      m -= 1;
      hi = x + y;
      const yr = hi - x;
      lo = y - yr;
      if (lo !== 0) break;
    }
    // Round half to even when the truncation went towards zero.
    if (m > 0 && ((lo < 0 && p[m - 1] < 0) || (lo > 0 && p[m - 1] > 0))) {
      const y = lo * 2;
      const x = hi + y;
      const yr = x - hi;
      if (y === yr) hi = x;
    }
    return hi;
  }

  /**
   * Return [hi, lo] with hi the correctly rounded sum and hi + lo carrying
   * the residual to about 106 bits.  Used to centre values without losing
   * the low bits of the mean.
   * @returns {[number, number]}
   */
  dd() {
    const S = this.value();
    let acc = [0, 0];
    for (let i = 0; i < this.n; i++) {
      acc = ddAddNumber(acc, this.p[i]);
    }
    const lo = acc[0] - S + acc[1];
    return [S, lo];
  }
}

/** Minimal double-double addition used only for residuals in Fsum.dd(). */
function ddAddNumber(x, b) {
  const s = x[0] + b;
  const e = x[0] - s + b;
  const lo = e + x[1];
  const hi = s + lo;
  return [hi, lo - (hi - s)];
}

/**
 * One-shot correctly rounded sum (convenience; allocates).
 * @param {ArrayLike<number>} a
 */
function fsum(a) {
  const acc = new Fsum(a.length + 1);
  for (let i = 0; i < a.length; i++) acc.add(a[i]);
  return acc.value();
}

module.exports = { Fsum, fsum };
