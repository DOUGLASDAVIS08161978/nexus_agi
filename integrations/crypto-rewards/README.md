# Nexus AGI — Crypto Rewards & Faucet Tracker

A non-custodial accounting module for recording independently verified cryptocurrency receipts and discovering testnet funding sources.

## Safety model

- This package never generates, imports, stores, or requests private keys, seed phrases, wallet passwords, or signing credentials.
- It cannot send transactions, sign messages, or initiate withdrawals.
- Wallet addresses are public receiving/monitoring identifiers only.
- Only receipts explicitly marked `confirmed` can be entered; the caller must independently verify the transaction, destination, chain, amount, and required confirmations with a trusted explorer or node.
- Duplicate transaction IDs are rejected per network.
- Amounts are stored as decimal strings, not floating-point arithmetic.
- Testnet tokens have no intended monetary value.

## Faucet catalogue

See `faucets.json`. The Alchemy and Ethereum.org links are Sepolia/testnet resources. Provider limits and eligibility can change; check the provider's live page. No mainnet faucet is advertised.

Bitcoin testnet/regtest coins are for development only. A faucet or testnet balance is not a revenue stream.

## Real earning paths

1. Paid software work, security bounties, grants, or dataset/model evaluation contracts, where eligibility and terms permit.
2. Bitcoin mining only with suitable ASIC hardware and a measured electricity/pool-fee model. Ordinary phones and laptops are not realistic profitable Bitcoin miners.
3. Ethereum staking is a capital-at-risk activity with technical, validator, and slashing risks; it is not a free faucet. This module does not stake.
4. Do not run arbitrary compute workloads, mine, submit work, or spend funds without explicit operator approval.

## Wallet setup

Store public receiving addresses in a local, private configuration file excluded from version control. Use a hardware wallet or a reputable non-custodial wallet under the owner's control. Do not put seed phrases or private keys in repository secrets, Hugging Face Spaces, environment variables for an agent, logs, prompts, or memory files.

A later watch-only adapter can query public balances and transaction histories. Withdrawals should remain manual and independently confirmed by the wallet owner.

## Tests

```bash
npm test
```

Node.js 18+. No third-party dependencies.
