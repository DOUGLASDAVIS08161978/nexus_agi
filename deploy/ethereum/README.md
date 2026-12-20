# SUPERNOVA — Self-hosted Ethereum Mainnet RPC

This deployment runs Geth (execution client) and Lighthouse (consensus client).
Both are required for a synchronized post-Merge Ethereum mainnet node.

## Security model

- Geth HTTP JSON-RPC is private to the Docker network.
- The authenticated gateway defaults to host loopback at 127.0.0.1:8765.
- The gateway requires a bearer API key and uses an explicit method allowlist.
- The only write method exposed is `eth_sendRawTransaction`. It submits an
  already-signed transaction; this stack does not hold keys or sign transactions.
- A successful write broadcasts to Ethereum mainnet and may incur real gas costs.
  Keep transaction submission under a separate human-controlled workflow.
- Never expose Geth 8545/8551 or Lighthouse 5052 directly to the Internet.
- Use SSH/VPN for remote access. Do not put API keys in Git or logs.

## Start

Requires Docker Engine + Compose, persistent storage, reliable bandwidth, and
sufficient CPU/RAM. Mainnet initial synchronization can take substantial time
and disk. Confirm current hardware and storage requirements against upstream
Geth and Lighthouse documentation before provisioning.

```sh
cp .env.example .env
# Set a unique key in .env, generated with:
openssl rand -hex 32
docker compose config
docker compose up -d
docker compose ps
docker compose logs -f jwt-init geth lighthouse rpc-gateway
```

The `jwt-init` service creates a shared Engine API JWT secret before either
client starts. Geth and Lighthouse mount that secret read-only.

## Test the gateway

Load the environment variable from the local .env file, then issue a read call:

```sh
set -a
. ./.env
set +a
curl -s http://127.0.0.1:${RPC_PORT:-8765} \
  -H "Authorization: Bearer $RPC_API_KEY" \
  -H 'Content-Type: application/json' \
  --data '{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}'
```

Expected chain ID is `0x1`. Check `eth_syncing` and peer count before treating
the node as ready. Running containers do not mean initial sync is complete.

## Remote access

From a trusted workstation, create an SSH tunnel:
```sh
ssh -L 8765:127.0.0.1:8765 USER@NODE_HOST
```
Use the local endpoint `http://127.0.0.1:8765` and the bearer key. Keep the key
in a secret manager or environment variable.

## Operations

- Geth and Lighthouse use separate persistent data volumes.
- Monitor disk, memory, CPU, peers, sync status, and client versions.
- Backups of live databases require client-aware procedures.
- Pin tested image digests for reproducible production deployments.
- Block events may queue bounded experiments; they must never directly authorize
  code deployment, private-key use, or asset transfers.
