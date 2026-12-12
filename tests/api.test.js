'use strict';
/*
 * HTTP-level tests.  Starts the service in-process on an ephemeral port.
 *
 *   node tests/api.test.js
 */

const assert = require('assert');
const http = require('http');
const { Coordinator } = require('../app/bn');
const { createServer } = require('../app/server');

let passed = 0;
const failures = [];
async function test(name, fn) {
  try {
    await fn();
    passed++;
    console.log(`ok   ${name}`);
  } catch (err) {
    failures.push({ name, err });
    console.log(`FAIL ${name}\n     ${err.message}`);
  }
}

function request(port, method, path, body) {
  return new Promise((resolve, reject) => {
    const payload =
      body === undefined ? null : Buffer.isBuffer(body) ? body : Buffer.from(JSON.stringify(body));
    const headers = {};
    if (payload) headers['content-length'] = payload.length;
    const req = http.request(
      { host: '127.0.0.1', port, path, method, headers },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try {
            json = text ? JSON.parse(text) : null;
          } catch (e) {
            json = null;
          }
          resolve({ status: res.statusCode, body: json, text });
        });
      },
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

(async () => {
  const server = createServer(new Coordinator({ dim: 1, eps: 1, alpha: 0.5 }));
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = server.address().port;
  const call = (method, path, body) => request(port, method, path, body);

  await test('healthz reports ok', async () => {
    const r = await call('GET', '/healthz');
    assert.strictEqual(r.status, 200);
    assert.strictEqual(r.body.ok, true);
  });

  await test('unknown route returns 404 JSON', async () => {
    const r = await call('GET', '/nope');
    assert.strictEqual(r.status, 404);
    assert.strictEqual(r.body.error, 'not_found');
  });

  await test('full worked example over HTTP', async () => {
    assert.strictEqual((await call('POST', '/v1/reset')).status, 200);
    assert.strictEqual((await call('POST', '/v1/slices', { id: 'v1', x: 2, t: 1 })).status, 200);
    assert.strictEqual((await call('POST', '/v1/slices', { id: 'v2', x: 0, t: 0 })).status, 200);
    assert.strictEqual(
      (
        await call('POST', '/v1/steps', {
          id: '1',
          items: [{ x: 1, g: 2 }, { x: 9, g: 9, mask: 0 }],
        })
      ).status,
      200,
    );
    await call('POST', '/v1/steps', { id: '2', items: [{ x: 3, g: -1 }, { x: 5, g: 2 }] });
    await call('POST', '/v1/steps', { id: '3', items: [{ x: 1e20, g: 1e20 }] });

    const rejected = await call('POST', '/v1/commit', { eta: 1, delta: 2 });
    assert.strictEqual(rejected.body.committed, false);
    assert.strictEqual(rejected.body.version, 1);
    assert.strictEqual((await call('GET', '/v1/state')).body.version, 1);
    assert.deepStrictEqual((await call('GET', '/v1/state')).body.pending_steps, ['1', '2', '3']);

    const w = await call('DELETE', '/v1/steps/3');
    assert.strictEqual(w.body.withdrawn, true);

    const fwd = await call('POST', '/v1/forward', { step_id: '1' });
    assert.ok(Math.abs(fwd.body.steps[0].items[0].dx[0] - 0.17407765595569785) <= 1e-12);
    assert.deepStrictEqual(fwd.body.steps[0].items[1], { mask: 0, y: [0], dx: [0] });

    const ok = await call('POST', '/v1/commit', { eta: 1, delta: 2 });
    assert.strictEqual(ok.body.committed, true);
    assert.strictEqual(ok.body.version, 2);
    assert.ok(Math.abs(ok.body.loss - 1.562202049527641) <= 1e-9);
    assert.deepStrictEqual(ok.body.m, [1.5]);
    assert.deepStrictEqual(ok.body.v, [2.5]);
  });

  await test('streamed forward is byte-identical to the JSON interface', async () => {
    // Dedicated dim-3 server so this scenario is independent of the others.
    const c = new Coordinator({ dim: 3, eps: 1, alpha: 0.5 });
    const own = createServer(c);
    await new Promise((resolve) => own.listen(0, '127.0.0.1', resolve));
    const ownPort = own.address().port;
    const call2 = (method, path, body) => request(ownPort, method, path, body);
    for (let s = 0; s < 30; s++) {
      await call2('POST', '/v1/steps', {
        id: 's' + s,
        items: [
          { x: [s, s + 1, s * 0.5], g: [1, -1, 2] },
          { x: [s + 2, s + 3, s * 0.25], g: [0.5, 2, -3], mask: s % 5 === 0 ? 0 : 1 },
        ],
      });
    }
    const expected = JSON.stringify(c.forward({ includeItems: true }));
    const r = await call2('POST', '/v1/forward', { include_items: true });
    assert.strictEqual(r.status, 200);
    assert.strictEqual(r.text, expected);
    const body = JSON.parse(r.text);
    assert.deepStrictEqual(body.steps.map((s) => s.id), c.forward().steps.map((s) => s.id));
    assert.deepStrictEqual(body.steps[0].items[1], { mask: 0, y: [0, 0, 0], dx: [0, 0, 0] });
    own.close();
  });

  await test('streamed forward honours backpressure and survives a client abort', async () => {
    // Dedicated process-internal server so the abort never affects the
    // sequential scenarios below.
    const own = createServer(new Coordinator({ dim: 1, eps: 1, alpha: 0.5 }));
    await new Promise((resolve) => own.listen(0, '127.0.0.1', resolve));
    const ownPort = own.address().port;
    const call2 = (method, path, body) => request(ownPort, method, path, body);
    for (let s = 0; s < 200; s++) {
      await call2('POST', '/v1/steps', {
        id: 'b' + s,
        items: [{ x: s, g: 1 }, { x: s + 1, g: -1 }],
      });
    }
    // Start reading, then hang up mid-body: the handler must keep serving.
    await new Promise((resolve) => {
      const req = http.request(
        {
          host: '127.0.0.1',
          port: ownPort,
          path: '/v1/forward',
          method: 'POST',
          headers: { 'content-type': 'application/json' },
        },
        (res) => {
          res.once('data', () => {
            req.destroy();
            resolve();
          });
        },
      );
      req.on('error', () => resolve());
      req.end(JSON.stringify({ include_items: true }));
    });
    await new Promise((res) => setTimeout(res, 30));
    assert.strictEqual((await call2('GET', '/healthz')).body.ok, true);
    assert.strictEqual((await call2('POST', '/v1/forward', { step_id: 'b0' })).status, 200);
    // And the full response is still correct after the aborted one.
    const full = await call2('POST', '/v1/forward', { include_items: true });
    assert.strictEqual(full.status, 200);
    assert.strictEqual(full.body.steps.length, 200);
    own.close();
  });

  await test('forward snapshot pins version, batch and order across a commit', async () => {
    const own = createServer(new Coordinator({ dim: 1, eps: 1, alpha: 0.5 }));
    await new Promise((resolve) => own.listen(0, '127.0.0.1', resolve));
    const ownPort = own.address().port;
    const call2 = (method, path, body) => request(ownPort, method, path, body);
    await call2('POST', '/v1/slices', { id: 'v', x: 0, t: 0 });
    for (const id of ['x', 'y', 'z']) {
      await call2('POST', '/v1/steps', {
        id,
        items: [{ x: 1, g: 1 }, { x: 2, g: 2 }, { x: 3, g: 3 }],
      });
    }
    // Capture one batch's streamed response while a commit transitions the
    // coordinator underneath it: the snapshot must still report version 1.
    const got = await new Promise((resolve, reject) => {
      const body = JSON.stringify({ include_items: true, step_id: 'x' });
      const req = http.request(
        {
          host: '127.0.0.1',
          port: ownPort,
          path: '/v1/forward',
          method: 'POST',
          headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) },
        },
        (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
        },
      );
      req.on('error', reject);
      req.end(body);
      // Commit as soon as the request is in flight.
      setImmediate(() => {
        call2('POST', '/v1/commit', { eta: 0.1, delta: Number.MAX_VALUE }).catch(reject);
      });
    });
    const snapshot = JSON.parse(got);
    assert.strictEqual(snapshot.version, 1);
    assert.deepStrictEqual(snapshot.steps.map((s) => s.id), ['x']);
    assert.deepStrictEqual((await call2('GET', '/v1/state')).body.pending_steps, []);
    assert.strictEqual((await call2('GET', '/v1/state')).body.version, 2);
    own.close();
  });

  await test('inference returns committed statistics', async () => {
    const r = await call('POST', '/v1/infer', { x: 0 });
    const expected = -1.5 / Math.sqrt(3.5) - 1;
    assert.ok(Math.abs(r.body.y[0] - expected) <= 1e-12);
    assert.strictEqual(r.body.version, 2);
  });

  await test('inference with a 0 mask yields exactly 0', async () => {
    const r = await call('POST', '/v1/infer', { x: 5, mask: 0 });
    assert.deepStrictEqual(r.body.y, [0]);
  });

  await test('compact base64 step encoding accepts a batch', async () => {
    await call('POST', '/v1/reset');
    const xs = Float64Array.from([1, 3, 5]);
    const gs = Float64Array.from([1, 2, 3]);
    const enc = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
    const r = await call('POST', '/v1/steps', {
      id: 'cmp',
      count: 3,
      x: enc(xs),
      g: enc(gs),
    });
    assert.strictEqual(r.status, 200);
    const f = await call('POST', '/v1/forward', { step_id: 'cmp' });
    assert.strictEqual(f.body.M, 3);
    assert.strictEqual(f.body.mu[0], 3);
  });

  await test('malformed JSON is a 400', async () => {
    const r = await request(port, 'POST', '/v1/steps', Buffer.from('{not json'));
    assert.strictEqual(r.status, 400);
  });

  await test('conflicting step rewrite is 409 and preserves state', async () => {
    await call('POST', '/v1/reset');
    await call('POST', '/v1/steps', { id: 'a', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }] });
    const r = await call('POST', '/v1/steps', { id: 'a', items: [{ x: 1, g: 1 }, { x: 9, g: 9 }] });
    assert.strictEqual(r.status, 409);
    const f = await call('POST', '/v1/forward', { step_id: 'a' });
    assert.strictEqual(f.body.M, 2);
    assert.strictEqual(f.body.mu[0], 1.5);
  });

  await test('duplicate step submission is idempotent', async () => {
    const r = await call('POST', '/v1/steps', { id: 'a', items: [{ x: 1, g: 1 }, { x: 2, g: 2 }] });
    assert.strictEqual(r.status, 200);
    assert.strictEqual(r.body.duplicate, true);
    assert.strictEqual((await call('POST', '/v1/forward', { step_id: 'a' })).body.M, 2);
  });

  await test('slice lifecycle: write, duplicate, withdraw', async () => {
    await call('POST', '/v1/reset');
    await call('POST', '/v1/slices', { id: 's', x: 1, t: 0 });
    const dup = await call('POST', '/v1/slices', { id: 's', x: 1, t: 0 });
    assert.strictEqual(dup.body.duplicate, true);
    const conflict = await call('POST', '/v1/slices', { id: 's', x: 2, t: 0 });
    assert.strictEqual(conflict.status, 409);
    const list = await call('GET', '/v1/slices');
    assert.strictEqual(list.body.slices.length, 1);
    const del = await call('DELETE', '/v1/slices/s');
    assert.strictEqual(del.body.withdrawn, true);
    assert.strictEqual((await call('GET', '/v1/slices')).body.slices.length, 0);
  });

  server.close();
  console.log(`\n${passed} passed, ${failures.length} failed`);
  if (failures.length > 0) process.exit(1);
})();
