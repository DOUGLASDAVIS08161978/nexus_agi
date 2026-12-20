'use strict';

/**
 * Hardened response-key serializer inspired by zzarcon/superagent-serializer.
 * Original project: https://github.com/zzarcon/superagent-serializer (MIT).
 *
 * This implementation is intentionally request-scoped: it never patches
 * SuperAgent's global Request prototype and never changes scalar values.
 */

const CASES = new Set([
  'upper', 'lower', 'snake', 'pascal', 'camel', 'kebab',
  'constant', 'title', 'capital', 'sentence'
]);
const BLOCKED_KEYS = new Set(['__proto__', 'prototype', 'constructor']);

function words(input) {
  return String(input)
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Za-z])([0-9])/g, '$1 $2')
    .replace(/([0-9])([A-Za-z])/g, '$1 $2')
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
    .split(/\s+/u)
    .filter(Boolean)
    .map(w => w.toLocaleLowerCase('en-US'));
}

function convertKey(key, style) {
  const parts = words(key);
  if (!parts.length) return '';
  const cap = s => s.charAt(0).toLocaleUpperCase('en-US') + s.slice(1);
  switch (style) {
    case 'upper': return parts.join(' ').toLocaleUpperCase('en-US');
    case 'lower': return parts.join(' ');
    case 'snake': return parts.join('_');
    case 'pascal': return parts.map(cap).join('');
    case 'camel': return parts[0] + parts.slice(1).map(cap).join('');
    case 'kebab': return parts.join('-');
    case 'constant': return parts.join('_').toLocaleUpperCase('en-US');
    case 'title': return parts.map(cap).join(' ');
    case 'capital': return parts.map(cap).join(' ');
    case 'sentence': return cap(parts.join(' '));
    default: throw new TypeError('Unsupported serialization case: ' + style);
  }
}

function serializePayload(value, style = 'camel', options = {}) {
  if (!CASES.has(style)) {
    throw new TypeError('Unsupported serialization case: ' + style);
  }
  const maxDepth = options.maxDepth ?? 100;
  const maxNodes = options.maxNodes ?? 100000;
  const collision = options.collision ?? 'error';
  const blockedKeyPolicy = options.blockedKeyPolicy ?? 'preserve';
  if (!Number.isSafeInteger(maxDepth) || maxDepth < 0) throw new TypeError('maxDepth must be a non-negative integer');
  if (!Number.isSafeInteger(maxNodes) || maxNodes < 1) throw new TypeError('maxNodes must be a positive integer');
  if (!['error', 'first', 'last'].includes(collision)) throw new TypeError('collision must be error, first, or last');
  if (!['preserve', 'reject'].includes(blockedKeyPolicy)) throw new TypeError('blockedKeyPolicy must be preserve or reject');

  let nodes = 0;
  const active = new WeakSet();

  function visit(input, depth) {
    nodes += 1;
    if (nodes > maxNodes) throw new RangeError('Maximum serialized node count exceeded');
    if (depth > maxDepth) throw new RangeError('Maximum serialization depth exceeded');
    if (input === null || typeof input !== 'object') return input;
    if (active.has(input)) throw new TypeError('Circular references are not supported');
    active.add(input);
    try {
      if (Array.isArray(input)) return input.map(item => visit(item, depth + 1));
      const output = Object.create(null);
      for (const key of Object.keys(input)) {
        if (blockedKeyPolicy === 'reject' && BLOCKED_KEYS.has(key)) {
          throw new TypeError('Blocked object key encountered');
        }
        const normalized = BLOCKED_KEYS.has(key) ? key : convertKey(key, style);
        if (Object.prototype.hasOwnProperty.call(output, normalized)) {
          if (collision === 'error') throw new TypeError('Key collision after serialization: ' + normalized);
          if (collision === 'first') continue;
        }
        Object.defineProperty(output, normalized, {
          value: visit(input[key], depth + 1),
          enumerable: true,
          configurable: true,
          writable: true
        });
      }
      return output;
    } finally {
      active.delete(input);
    }
  }
  return visit(value, 0);
}

function createJsonParser(style = 'camel', options = {}) {
  const maxBytes = options.maxBytes ?? 5 * 1024 * 1024;
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) throw new TypeError('maxBytes must be a positive integer');
  return function parseSerializedJson(response, callback) {
    let body = '';
    let bytes = 0;
    response.setEncoding('utf8');
    response.on('data', chunk => {
      bytes += Buffer.byteLength(chunk, 'utf8');
      if (bytes > maxBytes) {
        callback(new RangeError('Response exceeds serializer maxBytes'));
        response.destroy?.();
        return;
      }
      body += chunk;
    });
    response.on('end', () => {
      try {
        callback(null, serializePayload(JSON.parse(body), style, options));
      } catch (error) {
        callback(error);
      }
    });
    response.on('error', callback);
  };
}

/**
 * SuperAgent request plugin. Use per request:
 *   request.get(url).use(superagentSerializer({ style: 'camel' }))
 * It installs a JSON parser only on that request and does not patch globals.
 */
function superagentSerializer(options = {}) {
  const style = options.style ?? 'camel';
  const parser = createJsonParser(style, options);
  return function installSerializer(request) {
    if (!request || typeof request.parse !== 'function') {
      throw new TypeError('Expected a SuperAgent request with a parse() method');
    }
    request.parse(parser);
    return request;
  };
}

module.exports = {
  CASES: Object.freeze(Array.from(CASES)),
  convertKey,
  serializePayload,
  createJsonParser,
  superagentSerializer
};
