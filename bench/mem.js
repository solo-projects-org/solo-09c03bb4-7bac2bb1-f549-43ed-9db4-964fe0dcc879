'use strict';
const { Coordinator } = require('../app/bn');
const dim = 64;
const batches = 400;
const totalValues = 160000;
const totalItems = Math.ceil(totalValues / dim);
const per = Math.ceil(totalItems / batches);
const c = new Coordinator({ dim, eps: 1, alpha: 0.5 });
const t0 = process.hrtime.bigint();
let w = 0;
for (let b = 0; b < batches; b++) {
  const items = [];
  for (let k = 0; k < per && w < totalItems; k++, w++) {
    const x = new Array(dim);
    const g = new Array(dim);
    for (let d = 0; d < dim; d++) {
      x[d] = Math.sin(w * 0.01 + d);
      g[d] = Math.cos(w * 0.02 + d);
    }
    items.push({ x, g });
  }
  if (items.length) c.writeStep({ id: 'b' + b, items });
}
const t1 = process.hrtime.bigint();
c.forward({ includeItems: false });
const t2 = process.hrtime.bigint();
const m = process.memoryUsage();
console.log(JSON.stringify({
  values: w * dim,
  write_ms: +(Number(t1 - t0) / 1e6).toFixed(0),
  forward_ms: +(Number(t2 - t1) / 1e6).toFixed(1),
  rss_mb: +(m.rss / 1048576).toFixed(1),
  heap_mb: +(m.heapTotal / 1048576).toFixed(1),
  ext_mb: +(m.external / 1048576).toFixed(1),
}));
