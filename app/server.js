'use strict';
/*
 * HTTP service for the batch-norm coordinator.
 *
 * The service is single-writer: all mutating endpoints are serialized, so a
 * version is never observed half-updated.  Any commit is atomic: it either
 * publishes every pending micro-batch as one new version or rejects the whole
 * set and keeps the previous state.
 *
 * Endpoints
 * ---------
 *   GET    /healthz
 *   GET    /v1/state
 *   POST   /v1/reset
 *   POST   /v1/slices            {id, x, t, mask?}
 *   DELETE /v1/slices/:id
 *   GET    /v1/slices
 *   POST   /v1/steps             {id, items:[{x,g,mask?}]} or compact arrays
 *   DELETE /v1/steps/:id
 *   GET    /v1/steps
 *   POST   /v1/forward           {step_id?}       -> y, dx, dgamma, dbeta, stats
 *   POST   /v1/commit            {eta, delta, base_version?}
 *   POST   /v1/infer             {x, mask?}       -> y from current m, v
 *
 * Configuration (environment):
 *   PORT, HOST, DIM, EPS, ALPHA, MAX_PENDING_VALUES, MAX_BODY_BYTES
 */

const http = require('http');
const { Coordinator, ValidationError, LimitError } = require('./bn');
const { decodeF64, decodeU8, encodeF64 } = require('./codec');

const MAX_BODY_BYTES = intEnv('MAX_BODY_BYTES', 32 * 1024 * 1024);

function intEnv(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0) throw new Error(`${name} must be a non-negative integer`);
  return n;
}

function numEnv(name, fallback) {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) throw new Error(`${name} must be a finite number`);
  return n;
}

/** Build the coordinator from the environment. */
function createCoordinator(env = process.env) {
  const options = {
    dim: intEnvValue(env, 'DIM', 1),
    eps: numEnvValue(env, 'EPS', 1),
    alpha: numEnvValue(env, 'ALPHA', 0.5),
  };
  const maxPending = env.MAX_PENDING_VALUES;
  if (maxPending !== undefined && maxPending !== '') {
    const n = Number(maxPending);
    if (!Number.isInteger(n) || n < 1) {
      throw new Error('MAX_PENDING_VALUES must be a positive integer');
    }
    options.maxPendingValues = n;
  }
  return new Coordinator(options);
}

function intEnvValue(env, name, fallback) {
  const raw = env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0) throw new Error(`${name} must be a non-negative integer`);
  return n;
}

function numEnvValue(env, name, fallback) {
  const raw = env[name];
  if (raw === undefined || raw === '') return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n)) throw new Error(`${name} must be a finite number`);
  return n;
}

/** Normalize a step payload that may use the compact array encoding. */
function decodeStep(body, dim) {
  if (!body || typeof body !== 'object') throw new ValidationError('step must be an object');
  const id = body.id;
  if (body.items !== undefined) {
    return { id, items: body.items };
  }
  if (body.x === undefined || body.g === undefined) {
    throw new ValidationError('step needs items, or x and g');
  }
  const count = body.count;
  const xs = body.x;
  const gs = body.g;
  const masks = body.masks;

  // Allow array-of-arrays (dim > 1) as well as base64 flat buffers.
  if (Array.isArray(xs) && (dim === 1 || Array.isArray(xs[0]))) {
    const n = xs.length;
    if (!Array.isArray(gs) || gs.length !== n) {
      throw new ValidationError('x and g must have the same length');
    }
    const items = new Array(n);
    for (let i = 0; i < n; i++) {
      items[i] = { x: xs[i], g: gs[i], mask: Array.isArray(masks) ? masks[i] : masks };
    }
    return { id, items };
  }

  const xFlat = typeof xs === 'string' ? decodeF64(xs) : Float64Array.from(xs);
  const gFlat = typeof gs === 'string' ? decodeF64(gs) : Float64Array.from(gs);
  if (xFlat.length !== gFlat.length) {
    throw new ValidationError('x and g payloads must have the same length');
  }
  let maskArr = null;
  if (masks !== undefined && masks !== null) {
    maskArr = typeof masks === 'string' ? decodeU8(masks) : Uint8Array.from(masks);
  }
  const n = count !== undefined ? count : xFlat.length / dim;
  if (!Number.isInteger(n) || n < 0) throw new ValidationError('count must be a non-negative integer');
  if (xFlat.length !== n * dim) {
    throw new ValidationError(`x payload must hold count * dim = ${n * dim} values`);
  }
  if (maskArr && maskArr.length !== n) {
    throw new ValidationError('masks payload length must equal count');
  }
  const items = new Array(n);
  for (let i = 0; i < n; i++) {
    const x = new Array(dim);
    const g = new Array(dim);
    for (let c = 0; c < dim; c++) {
      x[c] = xFlat[i * dim + c];
      g[c] = gFlat[i * dim + c];
    }
    items[i] = { x, g, mask: maskArr ? maskArr[i] : 1 };
  }
  return { id, items };
}

function send(res, status, payload) {
  const body = Buffer.from(JSON.stringify(payload));
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': body.length,
    'cache-control': 'no-store',
  });
  res.end(body);
}

function readBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit) {
        const err = new ValidationError(`request body exceeds ${limit} bytes`);
        err.statusCode = 413;
        err.code = 'body_too_large';
        reject(err);
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

function parseJson(buf) {
  if (buf.length === 0) return {};
  try {
    return JSON.parse(buf.toString('utf8'));
  } catch (e) {
    throw new ValidationError('request body must be valid JSON');
  }
}

/**
 * Create the request handler around a coordinator.
 * @param {Coordinator} coordinator
 */
function createHandler(coordinator) {
  // Serialize everything: the coordinator is single-writer.
  let chain = Promise.resolve();
  const exclusive = (fn) => {
    const run = chain.then(fn, fn);
    chain = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  };

  return async function handle(req, res) {
    const url = new URL(req.url, 'http://localhost');
    const path = url.pathname.replace(/\/+$/, '') || '/';
    const method = req.method;

    try {
      if (method === 'GET' && (path === '/healthz' || path === '/health')) {
        return send(res, 200, { ok: true, version: coordinator.version });
      }

      if (method === 'GET' && path === '/v1/state') {
        return send(res, 200, coordinator.state());
      }

      if (method === 'POST' && path === '/v1/reset') {
        return await exclusive(async () => send(res, 200, coordinator.reset()));
      }

      if (method === 'GET' && path === '/v1/slices') {
        return send(res, 200, { slices: coordinator.listSlices() });
      }

      if (method === 'POST' && path === '/v1/slices') {
        const body = parseJson(await readBody(req, MAX_BODY_BYTES));
        return await exclusive(async () => {
          const result = coordinator.writeSlice(body);
          return send(res, 200, result);
        });
      }

      if (method === 'DELETE' && path.startsWith('/v1/slices/')) {
        const id = decodeURIComponent(path.slice('/v1/slices/'.length));
        return await exclusive(async () => send(res, 200, coordinator.withdrawSlice(id)));
      }

      if (method === 'GET' && path === '/v1/steps') {
        return send(res, 200, { steps: coordinator.listSteps() });
      }

      if (method === 'POST' && path === '/v1/steps') {
        const body = parseJson(await readBody(req, MAX_BODY_BYTES));
        const step = decodeStep(body, coordinator.dim);
        return await exclusive(async () => {
          const result = coordinator.writeStep(step);
          return send(res, 200, result);
        });
      }

      if (method === 'DELETE' && path.startsWith('/v1/steps/')) {
        const id = decodeURIComponent(path.slice('/v1/steps/'.length));
        return await exclusive(async () => send(res, 200, coordinator.withdrawStep(id)));
      }

      if (method === 'POST' && path === '/v1/forward') {
        const body = parseJson(await readBody(req, MAX_BODY_BYTES));
        const options = {};
        if (body.step_id !== undefined) options.stepId = body.step_id;
        if (body.stepId !== undefined) options.stepId = body.stepId;
        if (body.include_items !== undefined) options.includeItems = !!body.include_items;
        if (body.includeItems !== undefined) options.includeItems = !!body.includeItems;
        const result = coordinator.forward(options);
        return send(res, 200, result);
      }

      if (method === 'POST' && path === '/v1/commit') {
        const body = parseJson(await readBody(req, MAX_BODY_BYTES));
        return await exclusive(async () => {
          const result = coordinator.commit(body);
          return send(res, 200, result);
        });
      }

      if (method === 'POST' && path === '/v1/infer') {
        const body = parseJson(await readBody(req, MAX_BODY_BYTES));
        return send(res, 200, coordinator.infer(body));
      }

      if (method === 'GET' && path === '/v1/loss') {
        return send(res, 200, { version: coordinator.version, loss: coordinator.loss() });
      }

      return send(res, 404, { error: 'not_found', message: `no route for ${method} ${path}` });
    } catch (err) {
      const status = err.statusCode || 500;
      const code = err.code || 'internal_error';
      if (status >= 500) {
        // eslint-disable-next-line no-console
        console.error(err);
      }
      if (!res.headersSent) {
        return send(res, status, { error: code, message: err.message });
      }
      return res.end();
    }
  };
}

function createServer(coordinator) {
  const handler = createHandler(coordinator);
  return http.createServer((req, res) => {
    // Never leave a hung socket if a client aborts.
    req.on('error', () => {});
    Promise.resolve(handler(req, res)).catch((err) => {
      if (!res.headersSent) send(res, 500, { error: 'internal_error', message: String(err) });
    });
  });
}

if (require.main === module) {
  const coordinator = createCoordinator(process.env);
  const server = createServer(coordinator);
  const port = intEnv('PORT', 8080);
  const host = process.env.HOST || '0.0.0.0';
  server.listen(port, host, () => {
    // eslint-disable-next-line no-console
    console.log(
      JSON.stringify({
        event: 'listening',
        host,
        port,
        dim: coordinator.dim,
        eps: coordinator.eps,
        alpha: coordinator.alpha,
      }),
    );
  });
  const shutdown = () => server.close(() => process.exit(0));
  process.on('SIGTERM', shutdown);
  process.on('SIGINT', shutdown);
}

module.exports = {
  createCoordinator,
  createHandler,
  createServer,
  decodeStep,
  encodeF64,
  LimitError,
};
