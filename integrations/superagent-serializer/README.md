# Nexus AGI — Safe SuperAgent Serializer

This integration takes the useful core idea from [zzarcon/superagent-serializer](https://github.com/zzarcon/superagent-serializer): normalize response object keys into a selected naming convention. The upstream package is MIT-licensed, version 0.2.2, and dates from 2017; its README documents upper, lower, snake, pascal, camel, kebab, constant, title, and capital cases. Its implementation wraps `Request.prototype.end` globally and depends on `normalize-object`.

Nexus uses a hardened, request-scoped implementation instead of installing that legacy global patch or inheriting its dependency.

## Capabilities

- Ten naming conventions: upper, lower, snake, pascal, camel, kebab, constant, title, capital, sentence.
- Recursive key normalization for objects nested inside arrays.
- Values are preserved; only object keys are converted.
- No mutation of the input.
- Null-prototype output objects and safe own-property definition.
- Dangerous property names can be rejected; by default they remain inert keys.
- Key collisions fail closed by default, with explicit first/last policies available.
- Configurable maximum depth, node count, and response bytes.
- Request-scoped SuperAgent parser; no global prototype modification.
- No required runtime dependency. SuperAgent is an optional peer dependency.

## Usage

```js
const request = require('superagent');
const { superagentSerializer, serializePayload } = require('./integrations/superagent-serializer');

request.get(process.env.OMEGA_API_URL)
  .use(superagentSerializer({ style: 'camel', maxBytes: 1024 * 1024 }))
  .then(response => {
    // response.body has normalized keys; status, headers, and other response
    // metadata remain on the SuperAgent response.
    consume(response.body);
  });
```

Standalone use (for RPC payloads or data from other HTTP clients):

```js
const normalized = serializePayload(rpcResult, 'camel');
```

## OMEGA / Ethereum integration boundary

Use this utility at the ingestion boundary after an Ethereum JSON-RPC response has been received and validated. It can normalize fields such as `block_number` to `blockNumber` for internal consumers. It does not connect to Ethereum, validate consensus, verify signatures, or make a chain event trustworthy. The Ethereum observer must still verify chain ID, block hashes, parent linkage, finality policy, and duplicate/reorg handling before committing observations to the research journal.

Never serialize arbitrary untrusted values into executable code, shell commands, SQL, or filesystem paths. This module is a data-shape adapter, not an authorization layer.

## Tests

From this directory:

```bash
npm test
```

Node.js 18+ is required. The tests use the built-in Node test runner and do not require installing SuperAgent.
