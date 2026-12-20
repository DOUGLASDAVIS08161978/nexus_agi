'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');

const NETWORKS = new Set(['ethereum-mainnet','ethereum-sepolia','bitcoin-mainnet','bitcoin-testnet','bitcoin-signet']);
const ASSETS = new Set(['ETH','SepoliaETH','BTC','tBTC']);
const TXID = /^(?:0x[a-fA-F0-9]{64}|[a-fA-F0-9]{64})$/;

function validateAddress(network, address) {
  if (typeof address !== 'string' || !address.trim()) throw new TypeError('A public wallet address is required.');
  const a = address.trim();
  if (network.startsWith('ethereum-') && !/^0x[a-fA-F0-9]{40}$/.test(a)) throw new TypeError('Invalid EVM address format.');
  if (network.startsWith('bitcoin-') && !/^(bc1|tb1|bcrt1)[a-zA-HJ-NP-Z0-9]{20,90}$|^[13mn2][1-9A-HJ-NP-Za-km-z]{25,60}$/.test(a)) {
    throw new TypeError('Unrecognized Bitcoin address format.');
  }
  return a;
}

function validateEntry(entry) {
  if (!entry || typeof entry !== 'object') throw new TypeError('Reward entry must be an object.');
  if (!NETWORKS.has(entry.network)) throw new TypeError('Unsupported network.');
  if (!ASSETS.has(entry.asset)) throw new TypeError('Unsupported asset.');
  if (!TXID.test(entry.txid || '')) throw new TypeError('A 32-byte transaction ID is required.');
  if (typeof entry.amount !== 'string' || !/^(?:0|[1-9]\d*)(?:\.\d{1,18})?$/.test(entry.amount) || Number(entry.amount) <= 0) {
    throw new TypeError('Amount must be a positive decimal string with up to 18 fractional digits.');
  }
  validateAddress(entry.network, entry.address);
  if (entry.status !== 'confirmed') throw new TypeError('Only independently confirmed on-chain receipts can enter the realized rewards ledger.');
  if (typeof entry.source !== 'string' || !entry.source.trim()) throw new TypeError('Reward source is required.');
  return {
    id: entry.id || crypto.randomUUID(),
    network: entry.network, asset: entry.asset, address: entry.address.trim(),
    txid: entry.txid.toLowerCase(), amount: entry.amount, source: entry.source.trim(),
    status: 'confirmed', confirmedAt: entry.confirmedAt || new Date().toISOString(),
    explorerUrl: entry.explorerUrl || null
  };
}

class RewardLedger {
  constructor(file = './crypto_rewards.json') { this.file = path.resolve(file); }
  async read() {
    try {
      const data = JSON.parse(await fs.readFile(this.file, 'utf8'));
      if (data.version !== 1 || !Array.isArray(data.entries)) throw new Error('Unsupported or corrupt reward ledger.');
      return data;
    } catch (e) {
      if (e.code === 'ENOENT') return { version: 1, entries: [] };
      throw e;
    }
  }
  async addConfirmed(entry) {
    const normalized = validateEntry(entry);
    const data = await this.read();
    if (data.entries.some(e => e.network === normalized.network && e.txid === normalized.txid)) {
      throw new Error('Duplicate transaction: this receipt is already recorded.');
    }
    data.entries.push(normalized);
    await fs.mkdir(path.dirname(this.file), { recursive: true });
    const tmp = this.file + '.' + process.pid + '.' + crypto.randomUUID() + '.tmp';
    let handle;
    try {
      handle = await fs.open(tmp, 'wx', 0o600);
      await handle.writeFile(JSON.stringify(data, null, 2) + '\n', 'utf8');
      await handle.sync();
      await handle.close(); handle = null;
      await fs.rename(tmp, this.file);
    } catch (e) {
      if (handle) await handle.close().catch(() => {});
      await fs.rm(tmp, { force: true }).catch(() => {});
      throw e;
    }
    return normalized;
  }
  async summary() {
    const data = await this.read();
    return { count: data.entries.length, entries: data.entries };
  }
}

module.exports = { RewardLedger, validateAddress, validateEntry, NETWORKS, ASSETS };
