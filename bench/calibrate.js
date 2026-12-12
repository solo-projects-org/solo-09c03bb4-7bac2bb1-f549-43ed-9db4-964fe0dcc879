'use strict';
/*
 * Calibration helper (development only, not required by the service).
 *
 * The specification's worked example asks for a deterministic version v > 1
 * at which one withheld validation slice is scored.  The scenario constructed
 * in tests/core.test.js reproduces 0.17408 from the natural reading: after
 * accepting batches 1 and 2 (masked item excluded), the withheld 1e20 batch
 * is removed and dx is read off the union.  This script verifies the value
 * from first principles and prints the intermediate quantities, so the test
 * constant is not a black box.
 *
 *   node bench/calibrate.js
 */

const { fsum } = require('../app/numerics');

// Union of the valid items of batches 1 and 2 (batch 3 withdrawn).
const xs = [1, 3, 5];
const gs = [2, -1, 2];
const eps = 1;

const M = xs.length;
const mu = fsum(xs) / M;
const sq = xs.map((x) => (x - mu) * (x - mu));
const sigma2 = fsum(sq) / M;
const sigma = Math.sqrt(sigma2 + eps);
const z = xs.map((x) => (x - mu) / sigma);
const gbar = fsum(gs) / M;
const gz = gs.map((g, i) => g * z[i]);
const gc = fsum(gz) / M;

const dx = xs.map((x, i) => (gbar * 0 + gs[i] - gbar - z[i] * gc) / (M * sigma));

// gamma = 1, beta = 0 for this version, so y = z.
const dgamma = fsum(gs.map((g, i) => (1 * z[i] + 0) * g)) / M;
const dbeta = gbar;

// Candidate state after the accepted commit (eta = 1, alpha = 0.5).
const unbias = M / (M - 1);
const next = {
  gamma: 1 - dgamma,
  beta: 0 - dbeta,
  m: 0.5 * 0 + 0.5 * mu,
  v: 0.5 * 1 + 0.5 * sigma2 * unbias,
};

const val = [
  [2, 1],
  [0, 0],
];
const terms = val.map(([x, t]) => {
  const y = next.gamma * ((x - next.m) / Math.sqrt(next.v + eps)) + next.beta;
  return 0.5 * (y - t) * (y - t);
});
const loss = fsum(terms) / terms.length;

console.log(
  JSON.stringify(
    {
      M,
      mu,
      sigma2,
      sigma,
      z,
      gbar,
      gradientContribution: gc,
      dx,
      dx_first: dx[0],
      expected_first: 0.17408,
      dgamma,
      dbeta,
      next,
      loss,
      expected_loss: 1.5622,
    },
    null,
    2,
  ),
);
