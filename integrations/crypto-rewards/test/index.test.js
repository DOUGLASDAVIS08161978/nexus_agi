'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { RewardLedger, validateAddress, validateEntry } = require('../index');

const evm = '0x' + 'a'.repeat(40);
const tx = '0x' + 'b'.repeat(64);
const good = (over = {}) => ({
  network:'ethereum-sepolia', asset:'SepoliaETH', address:evm, txid:tx,
  amount:'0.01', source:'alchemy-sepolia-faucet', status:'confirmed', ...over
});

test('validates EVM public address format', () => {
  assert.equal(validateAddress('ethereum-mainnet', evm), evm);
  assert.throws(() => validateAddress('ethereum-mainnet', 'not-an-address'), /Invalid EVM/);
});

test('accepts confirmed testnet reward and persists it', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nexus-rewards-'));
  const ledger = new RewardLedger(path.join(dir, 'rewards.json'));
  const entry = await ledger.addConfirmed(good());
  assert.equal(entry.amount, '0.01');
  assert.equal((await ledger.summary()).count, 1);
});

test('rejects pending or unconfirmed reward claims', () => {
  assert.throws(() => validateEntry(good({status:'pending'})), /confirmed/);
});

test('rejects duplicate transaction receipts', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'nexus-rewards-'));
  const ledger = new RewardLedger(path.join(dir, 'rewards.json'));
  await ledger.addConfirmed(good());
  await assert.rejects(() => ledger.addConfirmed(good()), /Duplicate transaction/);
});

test('rejects invalid amount, txid, and unknown network', () => {
  assert.throws(() => validateEntry(good({amount:'-1'})), /positive decimal/);
  assert.throws(() => validateEntry(good({txid:'123'})), /transaction ID/);
  assert.throws(() => validateEntry(good({network:'fake-chain'})), /Unsupported network/);
});
