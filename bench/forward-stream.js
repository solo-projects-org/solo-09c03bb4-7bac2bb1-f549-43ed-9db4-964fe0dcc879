'use strict';
/*
 * End-to-end acceptance scenario for the streamed `/v1/forward` path.
 *
 * Two cards report compact 64-dim batches: A the first 2400 samples, B the
 * last 100.  Each card then fetches a detail (`POST /v1/forward` with
 * `include_items=true`) — each detail is a full-union response of about
 * 6.6 MiB, so the pair is ~13.2 MiB.  Both readers pause after the first
 * sample, so the service is mid-response for both while B is withdrawn, its
 * `g` negated, and re-posted under the same id.  The commit then lands while
 * both details are still in flight; it must version up from the corrected
 * gradient and clear the pending set.  After the readers resume, both
 * details must still report the version, batch ids and sample order that were
 * current when each was requested.
 *
 * A third detail request is aborted mid-stream to show that one dropped
 * connection does not disturb the other details or the commit.
 *
 * Server resident memory is sampled from /proc/<pid>/status; the budget is
 * +8 MiB from just before the first query to the end of both streams.
 *
 *   node bench/forward-stream.js
 */

const http = require('http');
const fs = require('fs');
const path = require('path');
const { spawn } = require('child_process');
const { Coordinator } = require('../app/bn');
const { encodeF64 } = require('../app/codec');

const MiB = 1024 * 1024;
const DIM = 64;
const A = 2400;
const B = 100;
const N = A + B;

function buildData() {
  const xs = new Float64Array(N * DIM);
  const gs = new Float64Array(N * DIM);
  for (let w = 0; w < N; w++) {
    for (let d = 0; d < DIM; d++) {
      xs[w * DIM + d] = Math.sin(w * 0.01 + d) * 3;
      gs[w * DIM + d] = Math.cos(w * 0.02 + d);
    }
  }
  return { xs, gs };
}

function rssKiB(pid) {
  try {
    const s = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
    const m = /VmRSS:\s+(\d+)/.exec(s);
    return m ? +m[1] : 0;
  } catch (e) {
    return 0;
  }
}

function request(port, method, path, body) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const headers = { 'content-type': 'application/json' };
    if (payload) headers['content-length'] = payload.length;
    const req = http.request({ host: '127.0.0.1', port, path, method, headers }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () =>
        resolve({ status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }),
      );
    });
    req.on('error', reject);
    req.end(payload);
  });
}

const parse = (r) => JSON.parse(r.text);

/**
 * Start a streamed forward, read until `untilBytes` have arrived, then stop
 * reading until `release` resolves; afterwards drain to the end.
 *
 * While the reader is paused the server's socket buffer fills and the
 * generator parks in its drain wait, so this is exactly the window in which
 * the resident footprint has to stay bounded.  `ready` resolves once the
 * pause has been entered.
 */
function streamHeld(port, body, untilBytes, release) {
  let readyResolve;
  const ready = new Promise((r) => (readyResolve = r));
  const done = new Promise((resolve, reject) => {
    const payload = Buffer.from(JSON.stringify(body));
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path: '/v1/forward',
        method: 'POST',
        headers: { 'content-type': 'application/json', 'content-length': payload.length },
      },
      (res) => {
        const chunks = [];
        let received = 0;
        let held = false;
        res.on('data', (c) => {
          chunks.push(c);
          received += c.length;
          if (!held && received >= untilBytes) {
            held = true;
            res.pause();
            readyResolve();
            release.then(() => res.resume());
          }
        });
        res.on('end', () =>
          resolve({ status: res.statusCode, text: Buffer.concat(chunks).toString('utf8') }),
        );
      },
    );
    req.on('error', reject);
    req.end(payload);
  });
  return { ready, done };
}

/** Open a forward request, read one chunk, then abort. */
function streamAbort(port, body) {
  return new Promise((resolve) => {
    const payload = Buffer.from(JSON.stringify(body));
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        path: '/v1/forward',
        method: 'POST',
        headers: { 'content-type': 'application/json', 'content-length': payload.length },
      },
      (res) => {
        res.once('data', () => {
          req.destroy();
          resolve(true);
        });
      },
    );
    req.on('error', () => resolve(true));
    req.end(payload);
  });
}

function assert(cond, message) {
  if (!cond) throw new Error(message);
}

function inProcessReference(xs, gs, negG) {
  const c = new Coordinator({ dim: DIM, eps: 1, alpha: 0.5 });
  c.writeStep({
    id: 'A',
    items: Array.from({ length: A }, (_, w) => ({
      x: Array.from(xs.subarray(w * DIM, (w + 1) * DIM)),
      g: Array.from(gs.subarray(w * DIM, (w + 1) * DIM)),
    })),
  });
  c.writeStep({
    id: 'B',
    items: Array.from({ length: B }, (_, w) => ({
      x: Array.from(xs.subarray((A + w) * DIM, (A + w + 1) * DIM)),
      g: Array.from(negG.subarray(w * DIM, (w + 1) * DIM)),
    })),
  });
  return c;
}

/** Split / merge / reorder / padding invariance at 64 dims, tol 1e-9. */
function checkInvariance(xs, gs, negG) {
  const items = [];
  for (let w = 0; w < 50; w++) {
    items.push({
      x: Float64Array.from(xs.subarray(w * DIM, (w + 1) * DIM)),
      g: Float64Array.from(gs.subarray(w * DIM, (w + 1) * DIM)),
      mask: w % 7 === 0 ? 0 : 1,
    });
  }
  const asInput = (it) => ({ x: Array.from(it.x), g: Array.from(it.g), mask: it.mask });

  const whole = new Coordinator({ dim: DIM });
  whole.writeStep({ id: 'all', items: items.map(asInput) });
  const base = whole.forward({ includeItems: true });

  const split = new Coordinator({ dim: DIM });
  items.forEach((it, i) => split.writeStep({ id: 'p' + i, items: [asInput(it)] }));
  const fs = split.forward({ includeItems: true });

  const reordered = new Coordinator({ dim: DIM });
  const order = items.map((_, i) => i).reverse();
  order.forEach((i) => reordered.writeStep({ id: 'q' + i, items: [asInput(items[i])] }));
  const fr = reordered.forward({ includeItems: true });

  // Padding: the same batches with extra masked items carrying garbage.
  const padded = new Coordinator({ dim: DIM });
  items.forEach((it, i) => {
    const extra = Array.from({ length: 3 }, (_, k) => ({
      x: Array.from({ length: DIM }, () => 1e6 + i + k),
      g: Array.from({ length: DIM }, () => -1e6 - k),
      mask: 0,
    }));
    padded.writeStep({ id: 'r' + i, items: [asInput(it), ...extra] });
  });
  const fp = padded.forward({ includeItems: true });

  const summary = ['mu', 'sigma2', 'sigma', 'dgamma', 'dbeta'];
  const maxSummaryDiff = (f) =>
    Math.max(
      ...summary.flatMap((k) => base[k].map((v, c) => Math.abs(v - f[k][c]))),
    );
  assert(maxSummaryDiff(fs) <= 1e-9, `split summary diff ${maxSummaryDiff(fs)}`);
  assert(maxSummaryDiff(fr) <= 1e-9, `reorder summary diff ${maxSummaryDiff(fr)}`);
  assert(maxSummaryDiff(fp) <= 1e-9, `padding summary diff ${maxSummaryDiff(fp)}`);

  // Per-sample y/dx for the split case, matched by batch label.
  let maxYdx = 0;
  for (let i = 0; i < items.length; i++) {
    const a = base.steps[0].items[i];
    const s = fs.steps.find((st) => st.id === 'p' + i).items[0];
    const r = fr.steps.find((st) => st.id === 'q' + i).items[0];
    const p = fp.steps.find((st) => st.id === 'r' + i).items[0];
    for (let c = 0; c < DIM; c++) {
      maxYdx = Math.max(
        maxYdx,
        Math.abs(a.y[c] - s.y[c]),
        Math.abs(a.dx[c] - s.dx[c]),
        Math.abs(a.y[c] - r.y[c]),
        Math.abs(a.dx[c] - r.dx[c]),
        Math.abs(a.y[c] - p.y[c]),
        Math.abs(a.dx[c] - p.dx[c]),
      );
    }
    if (items[i].mask === 0) {
      assert(a.y.every((v) => v === 0) && a.dx.every((v) => v === 0), `masked output ${i}`);
    }
  }
  assert(maxYdx <= 1e-9, `y/dx invariance diff ${maxYdx}`);
  // Padding positions are exactly zero.
  for (const out of fp.steps) {
    for (let i = 1; i <= 3; i++) {
      assert(
        out.items[i].mask === 0 && out.items[i].y.every((v) => v === 0) &&
          out.items[i].dx.every((v) => v === 0),
        `padding output not zero in ${out.id}`,
      );
    }
  }
  return { maxSummaryDiff: Math.max(maxSummaryDiff(fs), maxSummaryDiff(fr), maxSummaryDiff(fp)), maxYdx };
}

(async () => {
  const { xs, gs } = buildData();
  const negG = new Float64Array(B * DIM);
  for (let i = 0; i < B * DIM; i++) negG[i] = -gs[A * DIM + i];

  const dataBytes = 2 * N * DIM * 8;
  console.log(`input data: ${(dataBytes / MiB).toFixed(1)} MiB (${N} samples of ${DIM})`);

  const inv = checkInvariance(xs, gs, negG);
  console.log(
    `invariance: summary ${inv.maxSummaryDiff.toExponential(2)}, y/dx ${inv.maxYdx.toExponential(2)}`,
  );

  // Pick a free port, then hand it to the service process.
  const probe = http.createServer();
  await new Promise((resolve) => probe.listen(0, '127.0.0.1', resolve));
  const freePort = probe.address().port;
  await new Promise((resolve) => probe.close(resolve));

  const server = spawn(
    process.execPath,
    [
      '--max-old-space-size=48',
      '--max-semi-space-size=1',
      path.join(__dirname, '..', 'app', 'server.js'),
    ],
    {
      env: { ...process.env, PORT: String(freePort), HOST: '127.0.0.1', DIM: String(DIM) },
      stdio: ['ignore', 'pipe', 'inherit'],
    },
  );
  await new Promise((resolve, reject) => {
    const deadline = Date.now() + 10000;
    (function poll() {
      const req = http.get({ host: '127.0.0.1', port: freePort, path: '/healthz' }, (res) => {
        res.resume();
        res.on('end', resolve);
      });
      req.on('error', () => {
        if (Date.now() > deadline) reject(new Error('service did not start'));
        else setTimeout(poll, 50);
      });
    })();
  });
  const port = freePort;
  const pid = server.pid;

  try {
    await request(port, 'POST', '/v1/reset', {});
    await request(port, 'POST', '/v1/slices', { id: 'val', x: 1, t: 0 });

    const aBody = {
      id: 'A',
      count: A,
      x: encodeF64(xs.subarray(0, A * DIM)),
      g: encodeF64(gs.subarray(0, A * DIM)),
    };
    const bBody = {
      id: 'B',
      count: B,
      x: encodeF64(xs.subarray(A * DIM)),
      g: encodeF64(gs.subarray(A * DIM)),
    };
    assert((await request(port, 'POST', '/v1/steps', aBody)).status === 200, 'A upload');
    assert((await request(port, 'POST', '/v1/steps', bBody)).status === 200, 'B upload');

    const rssBefore = rssKiB(pid);
    console.log(`RSS before first query: ${(rssBefore / 1024).toFixed(1)} MiB`);

    // --- Two cards each open a detail and pause after the first sample. --
    let release1;
    let release2;
    const hold1 = new Promise((r) => (release1 = r));
    const hold2 = new Promise((r) => (release2 = r));
    const d1 = streamHeld(port, { include_items: true }, 4096, hold1);
    await d1.ready;
    const rssFirst = rssKiB(pid);
    console.log(`RSS after first detail opens: ${(rssFirst / 1024).toFixed(1)} MiB`);

    // --- B is withdrawn, g negated, re-posted under the same id. --------
    const del = await request(port, 'DELETE', '/v1/steps/B');
    assert(parse(del).withdrawn === true, 'B withdraw');
    const rew = await request(port, 'POST', '/v1/steps', {
      id: 'B',
      count: B,
      x: bBody.x,
      g: encodeF64(negG),
    });
    assert(rew.status === 200, `negated B: ${rew.text}`);

    // --- Second card opens its detail and pauses after the first sample. -
    const d2 = streamHeld(port, { include_items: true }, 4096, hold2);
    await d2.ready;

    // --- A third connection drops mid-stream. ---------------------------
    await streamAbort(port, { include_items: true });
    await new Promise((r) => setTimeout(r, 100));

    const rssHeld = rssKiB(pid);
    console.log(`RSS while both details are paused: ${(rssHeld / 1024).toFixed(1)} MiB`);

    // --- Commit lands while both streams are still in flight. -----------
    const commit = parse(
      await request(port, 'POST', '/v1/commit', { eta: 0.1, delta: Number.MAX_VALUE }),
    );
    assert(commit.committed === true, `commit rejected: ${JSON.stringify(commit)}`);
    assert(commit.version === 2, `commit version ${commit.version}`);
    const state = parse(await request(port, 'GET', '/v1/state'));
    assert(state.version === 2, 'state version');
    assert(state.pending_steps.length === 0, 'pending not cleared');

    // Corrected gradient: gamma = 1 - eta*dgamma, beta = -eta*dbeta.
    const ref = inProcessReference(xs, gs, negG).forward({ includeItems: false });
    for (let c = 0; c < DIM; c++) {
      assert(Math.abs(commit.gamma[c] - (1 - 0.1 * ref.dgamma[c])) <= 1e-9,
        `gamma[${c}] not from corrected gradient`);
      assert(Math.abs(commit.beta[c] - -0.1 * ref.dbeta[c]) <= 1e-9,
        `beta[${c}] not from corrected gradient`);
    }

    // --- Readers resume; both details must still be their own snapshots. -
    release1();
    release2();
    const [r1, r2] = await Promise.all([d1.done, d2.done]);
    assert(r1.status === 200 && r2.status === 200, 'detail status after resume');

    const f1 = JSON.parse(r1.text);
    const f2 = JSON.parse(r2.text);
    for (const [name, f] of [['first', f1], ['second', f2]]) {
      assert(f.version === 1, `${name} detail version ${f.version}`);
      assert(f.steps.length === 2, `${name} detail batch count`);
      assert(f.steps.map((s) => s.id).join(',') === 'A,B', `${name} detail order`);
      assert(f.steps[0].count === A && f.steps[1].count === B, `${name} detail counts`);
    }
    // First detail saw B's original gradient; second saw the negated one.
    const firstB = f1.steps[1].items[0].dx;
    const secondB = f2.steps[1].items[0].dx;
    assert(JSON.stringify(firstB) !== JSON.stringify(secondB), 'B gradient not corrected');
    // y depends only on x, so both details agree on it.
    assert(JSON.stringify(f1.steps[0].items[0].y) === JSON.stringify(f2.steps[0].items[0].y),
      'A y changed between details');

    const rssEnd = rssKiB(pid);
    const growth = rssEnd - rssBefore;
    console.log(`RSS after both details drained: ${(rssEnd / 1024).toFixed(1)} MiB ` +
      `(+${(growth / 1024).toFixed(2)} MiB)`);
    assert(growth <= 8 * 1024, `RSS grew ${(growth / 1024).toFixed(2)} MiB (> 8 MiB)`);

    console.log(
      JSON.stringify({
        ok: true,
        rssGrowthMiB: +(growth / 1024).toFixed(3),
        detailMiB: +(Buffer.byteLength(r1.text) / MiB).toFixed(2),
        pairMiB: +((Buffer.byteLength(r1.text) + Buffer.byteLength(r2.text)) / MiB).toFixed(2),
        invariance: { summary: inv.maxSummaryDiff, ydx: inv.maxYdx },
      }),
    );
  } finally {
    server.kill('SIGTERM');
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
