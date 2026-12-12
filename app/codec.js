'use strict';
/*
 * JSON <-> typed-array helpers for the binary request format.
 *
 * A micro-batch may carry its items either as plain JSON objects
 *   {"items":[{"x":[..],"g":[..],"mask":1}, ...]}
 * or compactly as
 *   {"x": base64LittleEndianFloat64, "g": base64, "masks": base64Uint8,
 *    "count": N}
 * aiming to keep large batches cheap to transfer.
 */

function decodeF64(base64) {
  const buf = Buffer.from(base64, 'base64');
  if (buf.length % 8 !== 0) {
    throw new Error('float64 payload length must be a multiple of 8 bytes');
  }
  const ab = new ArrayBuffer(buf.length);
  const out = new Float64Array(ab);
  const view = new Uint8Array(ab);
  view.set(buf);
  return out;
}

function decodeU8(base64) {
  const buf = Buffer.from(base64, 'base64');
  const ab = new ArrayBuffer(buf.length);
  const out = new Uint8Array(ab);
  out.set(buf);
  return out;
}

function encodeF64(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

function encodeU8(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

module.exports = { decodeF64, decodeU8, encodeF64, encodeU8 };
