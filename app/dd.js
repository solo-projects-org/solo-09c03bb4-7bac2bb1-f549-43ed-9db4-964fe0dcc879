'use strict';
/*
 * Double-double (about 106-bit) arithmetic for the quantities that need more
 * than double precision.
 *
 * Why it is needed
 * ----------------
 * Batch statistics must not change when every x is translated by a large
 * constant (the spec tests x +/- 1e9).  With values near 1e9 the spread is
 * below ulp(mean) ~ 1.2e-7, so computing x - mu in plain doubles loses the
 * low bits and z = (x - mu) / sigma changes under translation.  Accumulating
 * the mean and the centred squares in double-double keeps enough precision
 * for z to be bit-stable.
 *
 * A double-double is a two-element array [hi, lo] with |lo| <= ulp(hi) / 2.
 * The routines follow Dekker / Knuth error-free transformations and assume
 * IEEE-754 arithmetic with round-to-nearest.
 */

const SPLITTER = 134217729; // 2^27 + 1

function twoSum(a, b) {
  const s = a + b;
  const bb = s - a;
  return [s, a - (s - bb) + (b - bb)];
}

function quickTwoSum(a, b) {
  const s = a + b;
  return [s, b - (s - a)];
}

function twoProd(a, b) {
  const p = a * b;
  const ca = SPLITTER * a;
  const ah = ca - (ca - a);
  const al = a - ah;
  const cb = SPLITTER * b;
  const bh = cb - (cb - b);
  const bl = b - bh;
  return [p, ah * bh - p + ah * bl + al * bh + al * bl];
}

const ZERO = [0, 0];

function fromNumber(a) {
  return [a, 0];
}

function add(x, y) {
  const [s, e] = twoSum(x[0], y[0]);
  return quickTwoSum(s, e + x[1] + y[1]);
}

function sub(x, y) {
  return add(x, [-y[0], -y[1]]);
}

function addNumber(x, b) {
  const [s, e] = twoSum(x[0], b);
  return quickTwoSum(s, e + x[1]);
}

function mulNumber(x, b) {
  const [p, e] = twoProd(x[0], b);
  return quickTwoSum(p, e + x[1] * b);
}

function divNumber(x, b) {
  const q1 = x[0] / b;
  let [p, e] = twoProd(q1, b);
  const r = ((x[0] - p - e) + x[1]) / b;
  return quickTwoSum(q1, r);
}

function sqrt(x) {
  if (x[0] === 0 && x[1] === 0) {
    return [0, 0];
  }
  const s = Math.sqrt(x[0]);
  // Newton correction: (x - s*s) / (2 s), evaluated in double-double.
  const [p, e] = twoProd(s, s);
  const r0 = (x[0] - p - e) + x[1];
  const corr = r0 / (2 * s);
  return quickTwoSum(s, corr);
}

/** Double-double product of two double-double values. */
function mul(x, y) {
  const [p, e] = twoProd(x[0], y[0]);
  return quickTwoSum(p, e + x[0] * y[1] + x[1] * y[0]);
}

function toNumber(x) {
  return x[0] + x[1];
}

/** Compensated sum of an iterable of doubles expressed in double-double. */
function sumArray(a) {
  let acc = ZERO;
  for (let i = 0; i < a.length; i++) {
    acc = addNumber(acc, a[i]);
  }
  return acc;
}

module.exports = {
  ZERO,
  twoSum,
  quickTwoSum,
  twoProd,
  fromNumber,
  add,
  sub,
  addNumber,
  mulNumber,
  divNumber,
  mul,
  sqrt,
  toNumber,
  sumArray,
};
