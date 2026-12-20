'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { EventEmitter } = require('node:events');
const {
  convertKey, serializePayload, createJsonParser, superagentSerializer
} = require('../index');

test('supports documented naming cases', () => {
  assert.equal(convertKey('foo_bar', 'upper'), 'FOO BAR');
  assert.equal(convertKey('fooBar', 'lower'), 'foo bar');
  assert.equal(convertKey('Foo bar!', 'snake'), 'foo_bar');
  assert.equal(convertKey('foo.bar', 'pascal'), 'FooBar');
  assert.equal(convertKey('foo, bar', 'camel'), 'fooBar');
  assert.equal(convertKey('Foo? Bar.', 'kebab'), 'foo-bar');
  assert.equal(convertKey('Foo-Bar', 'constant'), 'FOO_BAR');
  assert.equal(convertKey('foo v. bar', 'title'), 'Foo V Bar');
  assert.equal(convertKey('foo_v_bar', 'capital'), 'Foo V Bar');
  assert.equal(convertKey('hello WORLD', 'sentence'), 'Hello world');
});

test('recursively transforms object keys and preserves arrays/scalars', () => {
  const input = { block_number: 42, transactions: [{ tx_hash: '0xabc', gas_used: 7 }], ok: true, nothing: null };
  const result = serializePayload(input, 'camel');
  assert.equal(result.blockNumber, 42);
  assert.equal(result.transactions[0].txHash, '0xabc');
  assert.equal(result.transactions[0].gasUsed, 7);
  assert.equal(result.ok, true);
  assert.equal(result.nothing, null);
  assert.equal(Object.getPrototypeOf(result), null);
});

test('does not mutate source data', () => {
  const source = { first_name: { inner_value: 1 } };
  serializePayload(source, 'camel');
  assert.deepEqual(source, { first_name: { inner_value: 1 } });
});

test('dangerous property names are preserved as inert own properties', () => {
  const source = JSON.parse('{"__proto__":{"polluted":true},"constructor":"x","safe_key":1}');
  const result = serializePayload(source, 'camel');
  assert.equal(Object.prototype.polluted, undefined);
  assert.equal(Object.prototype.hasOwnProperty.call(result, '__proto__'), true);
  assert.equal(result.safeKey, 1);
  assert.equal(Object.getPrototypeOf(result), null);
});

test('can reject dangerous property names explicitly', () => {
  const source = JSON.parse('{"__proto__":1}');
  assert.throws(() => serializePayload(source, 'camel', { blockedKeyPolicy: 'reject' }), /Blocked/);
});

test('detects key collisions rather than silently overwriting', () => {
  assert.throws(() => serializePayload({ foo_bar: 1, fooBar: 2 }, 'camel'), /collision/);
  assert.equal(serializePayload({ foo_bar: 1, fooBar: 2 }, 'camel', { collision: 'first' }).fooBar, 1);
  assert.equal(serializePayload({ foo_bar: 1, fooBar: 2 }, 'camel', { collision: 'last' }).fooBar, 2);
});

test('rejects unsupported cases and resource-limit violations', () => {
  assert.throws(() => serializePayload({}, 'nope'), /Unsupported/);
  assert.throws(() => serializePayload({ a: { b: 1 } }, 'camel', { maxDepth: 1 }), /depth/);
  assert.throws(() => serializePayload({ a: 1, b: 2 }, 'camel', { maxNodes: 2 }), /node count/);
});

test('detects circular structures', () => {
  const x = {}; x.self = x;
  assert.throws(() => serializePayload(x), /Circular/);
});

test('JSON parser transforms response body and enforces byte limit', async () => {
  const response = new EventEmitter();
  response.setEncoding = () => {};
  const parsed = new Promise(resolve => createJsonParser('snake')(
    response, (err, value) => resolve({ err, value })
  ));
  response.emit('data', '{"blockNumber":12}');
  response.emit('end');
  const result = await parsed;
  assert.equal(result.err, null);
  assert.equal(result.value.block_number, 12);

  const oversized = new EventEmitter();
  oversized.setEncoding = () => {};
  oversized.destroy = () => {};
  const failed = new Promise(resolve => createJsonParser('camel', { maxBytes: 2 })(
    oversized, err => resolve(err)
  ));
  oversized.emit('data', '{"x":1}');
  assert.match((await failed).message, /maxBytes/);
});

test('SuperAgent adapter is request-scoped and validates request', () => {
  let parser;
  const request = { parse(fn) { parser = fn; return this; } };
  assert.equal(superagentSerializer({ style: 'snake' })(request), request);
  assert.equal(typeof parser, 'function');
  assert.throws(() => superagentSerializer()({}), /SuperAgent request/);
});
