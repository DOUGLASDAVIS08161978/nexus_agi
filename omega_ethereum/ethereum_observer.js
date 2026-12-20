'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const MAINNET_CHAIN_ID = '0x1';
const ZERO_HASH = '0'.repeat(64);
const HASH_RE = /^0x[0-9a-fA-F]{64}$/;
function sha256(value) { return crypto.createHash('sha256').update(value).digest('hex'); }
function canonical(value) {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (value && typeof value === 'object') return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + canonical(value[k])).join(',') + '}';
  return JSON.stringify(value);
}
function hexQuantity(value, field) {
  if (typeof value !== 'string' || !/^0x[0-9a-f]+$/i.test(value)) throw new Error('Invalid Ethereum quantity: ' + field);
  return BigInt(value);
}
class JsonRpcClient {
  constructor(url, { fetchImpl = globalThis.fetch, timeoutMs = 10000 } = {}) {
    if (!url) throw new Error('ETHEREUM_RPC_URL is required.');
    const parsed = new URL(url);
    if (!['http:', 'https:'].includes(parsed.protocol)) throw new Error('This observer accepts HTTP(S) JSON-RPC endpoints only.');
    this.url = url; this.fetchImpl = fetchImpl; this.timeoutMs = timeoutMs; this.id = 0;
  }
  async call(method, params = []) {
    const controller = new AbortController(); const requestId = ++this.id;
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const response = await this.fetchImpl(this.url, { method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ jsonrpc: '2.0', id: requestId, method, params }), signal: controller.signal });
      if (!response.ok) throw new Error('Ethereum RPC HTTP ' + response.status);
      const body = await response.json();
      if (body.error) throw new Error('Ethereum RPC ' + body.error.code + ': ' + body.error.message);
      if (body.id !== requestId || body.jsonrpc !== '2.0' || !Object.hasOwn(body, 'result')) throw new Error('Malformed or mismatched Ethereum JSON-RPC response.');
      return body.result;
    } finally { clearTimeout(timer); }
  }
}
class EthereumMainnetObserver {
  constructor({ rpc, journalFile = './.omega/ethereum-mainnet.jsonl', checkpointFile = './.omega/ethereum-mainnet-checkpoint.json', onEvaluationEvent = async () => {} }) {
    if (!rpc || typeof rpc.call !== 'function') throw new Error('An RPC client is required.');
    this.rpc = rpc; this.journalFile = path.resolve(journalFile); this.checkpointFile = path.resolve(checkpointFile);
    this.onEvaluationEvent = onEvaluationEvent; this.lastJournalHash = ZERO_HASH; this.checkpoint = null;
  }
  async initialize() {
    await fs.mkdir(path.dirname(this.journalFile), { recursive: true }); await fs.mkdir(path.dirname(this.checkpointFile), { recursive: true });
    const chainId = await this.rpc.call('eth_chainId');
    if (String(chainId).toLowerCase() !== MAINNET_CHAIN_ID) throw new Error('Wrong network: expected Ethereum mainnet chainId 1, received ' + chainId);
    await this.verifyJournal();
    try {
      this.checkpoint = JSON.parse(await fs.readFile(this.checkpointFile, 'utf8'));
      if (this.checkpoint.chainId !== 1 || !Number.isSafeInteger(this.checkpoint.number) || !HASH_RE.test(this.checkpoint.hash)) throw new Error('Invalid checkpoint schema.');
    } catch (error) { if (error.code !== 'ENOENT') throw error; this.checkpoint = null; }
    return { chainId: 1, checkpoint: this.checkpoint };
  }
  async verifyJournal() {
    let content;
    try { content = await fs.readFile(this.journalFile, 'utf8'); }
    catch (error) { if (error.code === 'ENOENT') return { ok: true, records: 0, head: ZERO_HASH }; throw error; }
    let previous = ZERO_HASH; let records = 0;
    for (const line of content.split('\n').filter(Boolean)) {
      records++; let record;
      try { record = JSON.parse(line); } catch { throw new Error('Journal JSON corruption at record ' + records); }
      const { hash, ...payload } = record;
      if (payload.prevHash !== previous || hash !== sha256(canonical(payload))) throw new Error('Ethereum journal hash-chain verification failed at record ' + records);
      previous = hash;
    }
    this.lastJournalHash = previous; return { ok: true, records, head: previous };
  }
  async append(type, data) {
    const payload = { type, at: new Date().toISOString(), chainId: 1, prevHash: this.lastJournalHash, data };
    const record = { ...payload, hash: sha256(canonical(payload)) };
    await fs.appendFile(this.journalFile, JSON.stringify(record) + '\n', { mode: 0o600 });
    this.lastJournalHash = record.hash; return record;
  }
  async saveCheckpoint(block) {
    const value = { schemaVersion: 1, chainId: 1, number: Number(hexQuantity(block.number, 'number')), hash: block.hash, parentHash: block.parentHash, updatedAt: new Date().toISOString() };
    const temp = this.checkpointFile + '.' + process.pid + '.' + crypto.randomUUID() + '.tmp';
    const handle = await fs.open(temp, 'wx', 0o600);
    try { await handle.writeFile(JSON.stringify(value, null, 2) + '\n'); await handle.sync(); }
    finally { await handle.close(); }
    await fs.rename(temp, this.checkpointFile); this.checkpoint = value;
  }
  validateHeader(block) {
    if (!block || !HASH_RE.test(block.hash) || !HASH_RE.test(block.parentHash)) throw new Error('Malformed Ethereum block header.');
    const number = hexQuantity(block.number, 'number');
    if (number > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('Block number exceeds safe integer range.');
    hexQuantity(block.timestamp, 'timestamp'); return Number(number);
  }
  async processFinalizedBlock(block) {
    const number = this.validateHeader(block);
    if (this.checkpoint && number <= this.checkpoint.number) return { status: 'duplicate_or_old', number };
    if (this.checkpoint && (number !== this.checkpoint.number + 1 || block.parentHash.toLowerCase() !== this.checkpoint.hash.toLowerCase())) {
      await this.append('chain_continuity_fault', { observedNumber: number, observedParentHash: block.parentHash, expectedNumber: this.checkpoint.number + 1, expectedParentHash: this.checkpoint.hash });
      throw new Error('Finalized-chain continuity fault; stopped without advancing checkpoint. Investigate provider/network consistency.');
    }
    const summary = { number, hash: block.hash.toLowerCase(), parentHash: block.parentHash.toLowerCase(),
      timestamp: Number(hexQuantity(block.timestamp, 'timestamp')), gasUsed: block.gasUsed, gasLimit: block.gasLimit,
      transactionsRoot: block.transactionsRoot, stateRoot: block.stateRoot };
    await this.append('finalized_block_observed', summary); await this.saveCheckpoint(block);
    const evaluationEvent = { kind: 'ethereum_finalized_block', source: 'ethereum-mainnet', blockNumber: number,
      blockHash: summary.hash, trigger: 'schedule_one_bounded_research_evaluation', authority: 'non_executable_signal' };
    await this.append('research_evaluation_queued', evaluationEvent); await this.onEvaluationEvent(evaluationEvent);
    return { status: 'processed', number, hash: summary.hash, evaluationEvent };
  }
  async pollOnce() {
    const finalizedHead = await this.rpc.call('eth_getBlockByNumber', ['finalized', false]);
    if (!finalizedHead) throw new Error('Provider does not return a finalized block.');
    if (!this.checkpoint) {
      const result = await this.processFinalizedBlock(finalizedHead);
      return { finalized: result, caughtUp: true };
    }
    const target = Number(hexQuantity(finalizedHead.number, 'finalized.number')); let processed = 0;
    while (this.checkpoint.number < target) {
      const next = this.checkpoint.number + 1;
      const block = await this.rpc.call('eth_getBlockByNumber', ['0x' + next.toString(16), false]);
      if (!block) throw new Error('Provider omitted finalized block ' + next + '.');
      await this.processFinalizedBlock(block); processed++;
    }
    return { processed, finalizedHead: target, checkpoint: this.checkpoint.number };
  }
}
module.exports = { EthereumMainnetObserver, JsonRpcClient, canonical, sha256 };
if (require.main === module) {
  (async () => {
    const rpc = new JsonRpcClient(process.env.ETHEREUM_RPC_URL); const observer = new EthereumMainnetObserver({ rpc });
    await observer.initialize(); const intervalMs = Math.max(5000, Number(process.env.OMEGA_ETH_POLL_MS || 12000));
    console.log('OMEGA Ethereum mainnet observer started; finalized blocks only.');
    for (;;) {
      try { console.log(JSON.stringify(await observer.pollOnce())); }
      catch (error) { console.error('Observer paused: ' + error.message); }
      await new Promise(resolve => setTimeout(resolve, intervalMs));
    }
  })().catch(error => { console.error(error.stack || error.message); process.exitCode = 1; });
}
