# SUPERNOVA — Self-hosted Ethereum Mainnet RPC

This deployment runs an Ethereum execution client (Geth) plus a consensus client
(Lighthouse). Post-Merge Ethereum requires both clients for a functioning,
synchronized mainnet node.

## Security model

- Geth HTTP JSON-RPC is exposed only on the private Docker network.
- The public host mapping for the gateway defaults to 127.0.0.1:8765.
- The gateway requires a bearer API key.
- Read methods are explicitly allowlisted.
- The only write method is `eth_sendRawTransaction`, which accepts an already
  signed transaction. No private keys are stored, unlocked, or used here.
- Do not expose Geth's 8545/8551 or Lighthouse's 5052 ports to the public Internet.
- For remote administration, use an SSH tunnel or a private VPN and firewall rules.
- A compromised RPC key can submit signed transactions only if the caller already
  possesses signed payloads; it cannot create signatures.

## Start

Requires Docker Engine and the Compose plugin, Linux x86-64/ARM64 supported by
the selected upstream images, substantial persistent storage, and reliable
bandwidth. Mainnet initial sync can take a long time and consume substantial disk.

```sh
cp .env.example .env
# Replace RPC_API_KEY with: openssl rand -hex 32
docker compose up -d
docker compose ps
docker compose logs -f geth lighthouse rpc-gateway
```

From this directory, test the gateway:

```sh
curl -s http://127.0.0.1:8765 \
  -H "Authorization: Bearer $RPC_API_KEY" \
  -H 'Content-Type: application/json' \
  --data '{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}'
```

Expected chain ID is `0x1`. Check synchronization with `eth_syncing`; a
node is not ready merely because its containers are running.

## Remote access

On a trusted workstation, create an SSH tunnel to the host:
```sh
ssh -L 8765:127.0.0.1:8765 USER@NODE_HOST
```
Then use `http://127.0.0.1:8765` locally. Keep the bearer key in a secret
manager or environment variable, never in Git.

## Operational notes

- Geth's execution database and Lighthouse's beacon database are separate
  persistent Docker volumes.
- Back up configuration and operational metadata; database backups require
  client-aware procedures.
- Monitor disk, memory, CPU, peer count, sync status, and client versions.
- Pin tested image digests before production; floating tags are convenient for
  development but are not reproducible deployments.
- This is an RPC infrastructure layer, not an autonomous trading or wallet
  system. Block events should feed bounded experiments and independent tests;
  they must never directly authorize source-code deployment or asset transfers.
