# OMEGA Ethereum Mainnet Observer

This subsystem connects OMEGA to an Ethereum mainnet JSON-RPC endpoint using the standard Geth-compatible API. It is intentionally an observer, not a wallet, validator, transaction submitter, or autonomous code deployment mechanism.

## Why finalized-block polling

Geth supports JSON-RPC over HTTP and WebSocket. WebSocket `newHeads` subscriptions are useful for low-latency notifications, but Geth documents that notifications are connection-scoped, can be lost during disconnects, and can reflect chain reorganizations. The initial OMEGA adapter therefore polls the `finalized` block tag and backfills each missing block by number. This prioritizes reproducibility and continuity over sub-second latency.

## Safety and trust boundaries

- The endpoint must report `eth_chainId = 0x1`; other networks are rejected.
- Only finalized blocks are consumed.
- Parent hash and sequential height are checked against the checkpoint.
- A continuity fault halts advancement rather than guessing or silently skipping.
- Events are recorded in a SHA-256 hash-chained JSONL journal.
- The checkpoint is written atomically.
- A block queues one bounded research-evaluation signal. It does not execute generated code, edit source files, approve a candidate, change the active policy, sign a transaction, or spend funds.
- RPC providers are trusted inputs, not cryptographic proof. For stronger assurance, operate a self-hosted execution client plus consensus client and compare independent providers or verify headers against a trusted light client.

## Run

Node.js 18+ is required (uses built-in `fetch`). Set an HTTP(S) endpoint from a provider or your own Geth node:

```bash
export ETHEREUM_RPC_URL='https://YOUR_MAINNET_RPC_ENDPOINT'
node ethereum_observer.js
```

Optional polling interval: `OMEGA_ETH_POLL_MS=12000` (minimum enforced: 5000 ms).

The observer stores `.omega/ethereum-mainnet.jsonl` and `.omega/ethereum-mainnet-checkpoint.json` in its working directory. Treat RPC URLs as secrets if they contain API keys; do not commit them.

## Tests

```bash
node --test ethereum_observer.test.js
```

Tests use a deterministic fake JSON-RPC provider; they do not claim to have connected to live Ethereum mainnet. A live connection requires a configured endpoint and should first be run in read-only mode.
