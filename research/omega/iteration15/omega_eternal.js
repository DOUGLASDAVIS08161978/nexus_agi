import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";

const VERSION = 2;
const MAX_EVENTS = 2000;

function freshMemory() {
  return { schemaVersion: VERSION, project: { name: "GENESISMIND OMEGA", createdBy: "Douglas Shane Davis", architectCredit: "Claude", purpose: "Persistent, auditable experimental research." }, cycle: 0, continuousRuns: 0, totalRuntimeMs: 0, lastRunAt: null, lastSavedAt: null, events: [], activePolicy: { revision: 0, parameters: {} }, promotionHistory: [], legacy: {} };
}

function migrate(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("Invalid memory root.");
  if (raw.schemaVersion === VERSION) return raw;
  const m = freshMemory();
  m.project.createdBy = raw.createdBy ?? m.project.createdBy;
  m.project.architectCredit = raw.architect ?? m.project.architectCredit;
  m.project.createdAt = raw.created ?? new Date().toISOString();
  m.cycle = Number.isSafeInteger(raw.cycle) && raw.cycle >= 0 ? raw.cycle : 0;
  m.continuousRuns = Number.isSafeInteger(raw.continuousRuns) && raw.continuousRuns >= 0 ? raw.continuousRuns : 0;
  m.totalRuntimeMs = Number.isFinite(raw.totalRuntime) && raw.totalRuntime >= 0 ? Math.round(raw.totalRuntime * 1000) : 0;
  m.legacy = { purpose: raw.purpose ?? null, breakthroughs: Array.isArray(raw.breakthroughs) ? raw.breakthroughs : [], note: "Legacy quotations are historical records, not verified discoveries." };
  m.events.push({ id: randomUUID(), type: "memory_migrated", at: new Date().toISOString(), fromSchemaVersion: raw.schemaVersion ?? 1 });
  return m;
}

function validate(m) {
  if (m.schemaVersion !== VERSION || !Number.isSafeInteger(m.cycle) || m.cycle < 0 || !Number.isSafeInteger(m.continuousRuns) || m.continuousRuns < 0 || !Number.isFinite(m.totalRuntimeMs) || m.totalRuntimeMs < 0 || !Array.isArray(m.events) || !Array.isArray(m.promotionHistory)) throw new Error("Memory schema validation failed.");
  return m;
}

export class OmegaEternal {
  constructor({ memoryFile = "./omega_memory.json", journalFile = "./omega_events.jsonl" } = {}) { this.memoryFile = path.resolve(memoryFile); this.journalFile = path.resolve(journalFile); this.memory = null; this.controller = null; this.initialized = false; }
  async init() {
    if (this.initialized) return this.memory;
    await fs.mkdir(path.dirname(this.memoryFile), { recursive: true }); await fs.mkdir(path.dirname(this.journalFile), { recursive: true });
    try { this.memory = validate(migrate(JSON.parse(await fs.readFile(this.memoryFile, "utf8")))); }
    catch (error) {
      if (error.code !== "ENOENT") { const quarantine = `${this.memoryFile}.corrupt-${Date.now()}`; await fs.rename(this.memoryFile, quarantine); process.stderr.write(`Invalid memory quarantined at ${quarantine}: ${error.message}\n`); }
      this.memory = freshMemory(); this.memory.events.push({ id: randomUUID(), type: "memory_initialized", at: new Date().toISOString() });
    }
    this.memory.continuousRuns++; this.memory.lastRunAt = new Date().toISOString();
    await this.appendEvent({ type: "session_started", cycle: this.memory.cycle }); this.initialized = true; return this.memory;
  }
  async appendEvent(event) {
    const record = { id: randomUUID(), at: new Date().toISOString(), ...event };
    await fs.appendFile(this.journalFile, JSON.stringify(record) + "\n", { encoding: "utf8", flag: "a", mode: 0o600 });
    this.memory.events.push(record); if (this.memory.events.length > MAX_EVENTS) this.memory.events = this.memory.events.slice(-MAX_EVENTS); return record;
  }
  async saveMemory() {
    if (!this.initialized) throw new Error("Call init() before saveMemory().");
    this.memory.lastSavedAt = new Date().toISOString(); const tmp = `${this.memoryFile}.${process.pid}.${randomUUID()}.tmp`; let handle;
    try { handle = await fs.open(tmp, "wx", 0o600); await handle.writeFile(JSON.stringify(this.memory, null, 2) + "\n", "utf8"); await handle.sync(); await handle.close(); handle = null; await fs.rename(tmp, this.memoryFile); }
    catch (error) { if (handle) await handle.close().catch(() => {}); await fs.rm(tmp, { force: true }).catch(() => {}); throw error; }
    return this.memoryFile;
  }
  async recordCycle(details = {}) { if (!this.initialized) await this.init(); this.memory.cycle++; return this.appendEvent({ type: "cycle_completed", cycle: this.memory.cycle, details }); }
  async evaluateCandidate({ experimentId, hypothesis, baselineScores, candidateScores, validationSplitId, verificationSplitId, validationSampleIds = [], verificationSampleIds = [], constraints = {} }) {
    if (!this.initialized) await this.init();
    if (!experimentId || !hypothesis || !Array.isArray(baselineScores) || !Array.isArray(candidateScores) || baselineScores.length !== candidateScores.length || baselineScores.length < 5) throw new Error("Candidate evaluation requires an ID, hypothesis, and paired score arrays of length >= 5.");
    if (!validationSplitId || !verificationSplitId || validationSplitId === verificationSplitId) throw new Error("Validation and verification split IDs must differ.");
    const verificationSet = new Set(verificationSampleIds); if (validationSampleIds.some(id => verificationSet.has(id))) throw new Error("Validation and verification sample IDs overlap.");
    if (![...baselineScores, ...candidateScores].every(Number.isFinite)) throw new Error("Scores must be finite.");
    const gains = baselineScores.map((v, i) => v - candidateScores[i]); const mean = gains.reduce((a, b) => a + b, 0) / gains.length;
    const variance = gains.reduce((a, b) => a + (b - mean) ** 2, 0) / (gains.length - 1); const se = Math.sqrt(variance / gains.length);
    const t = gains.length < 6 ? 2.776 : gains.length < 10 ? 2.262 : gains.length < 15 ? 2.145 : gains.length < 20 ? 2.093 : 1.96;
    const ci = [mean - t * se, mean + t * se]; const baselineMean = baselineScores.reduce((a, b) => a + b, 0) / baselineScores.length;
    const relativeGain = mean / Math.max(Math.abs(baselineMean), 1e-12); const constraintsPass = Object.values(constraints).length > 0 && Object.values(constraints).every(v => v === true);
    const promoted = ci[0] > 0 && relativeGain >= 0.01 && constraintsPass;
    const result = { type: "candidate_evaluated", experimentId, hypothesis, validationSplitId, verificationSplitId, pairedRuns: gains.length, baselineMean, candidateMean: candidateScores.reduce((a, b) => a + b, 0) / candidateScores.length, meanPairedGain: mean, approximate95PercentCI: ci, relativeGain, constraints, decision: promoted ? "promoted" : "rejected", note: "Approximate empirical gate; not a guarantee under arbitrary distribution shift." };
    await this.appendEvent(result);
    if (promoted) { const previous = this.memory.activePolicy.revision; this.memory.activePolicy = { revision: previous + 1, experimentId, promotedAt: new Date().toISOString(), parameters: { experimentId } }; this.memory.promotionHistory.push({ experimentId, previousRevision: previous, newRevision: previous + 1 }); await this.appendEvent({ type: "policy_promoted", experimentId, revision: previous + 1 }); }
    await this.saveMemory(); return result;
  }
  async rollback(reason = "operator_requested") { if (!this.initialized) await this.init(); const previous = this.memory.activePolicy; this.memory.activePolicy = { revision: previous.revision + 1, parameters: {}, rolledBackFrom: previous.revision, rollbackReason: reason }; const event = await this.appendEvent({ type: "policy_rollback", revision: this.memory.activePolicy.revision, rolledBackFrom: previous.revision, reason }); await this.saveMemory(); return event; }
  async run({ maxCycles = 5, cycleDelayMs = 100, saveEveryCycles = 5, onCycle = async () => {} } = {}) {
    if (!Number.isSafeInteger(maxCycles) || maxCycles < 1 || !Number.isFinite(cycleDelayMs) || cycleDelayMs < 0 || !Number.isSafeInteger(saveEveryCycles) || saveEveryCycles < 1) throw new Error("Use a positive bounded cycle count, nonnegative delay, and positive save interval.");
    await this.init(); this.controller = new AbortController(); const signal = this.controller.signal; let last = performance.now(); let completed = 0;
    const sleep = ms => new Promise((resolve, reject) => { if (signal.aborted) return reject(new Error("Run stopped.")); const timer = setTimeout(resolve, ms); signal.addEventListener("abort", () => { clearTimeout(timer); reject(new Error("Run stopped.")); }, { once: true }); });
    try { while (completed < maxCycles && !signal.aborted) { const now = performance.now(); this.memory.totalRuntimeMs += Math.max(0, now - last); last = now; const event = await this.recordCycle({ runIndex: completed + 1 }); await onCycle(event, this.memory); completed++; if (this.memory.cycle % saveEveryCycles === 0) await this.saveMemory(); if (completed < maxCycles && cycleDelayMs > 0) await sleep(cycleDelayMs); } }
    finally { this.memory.totalRuntimeMs += Math.max(0, performance.now() - last); await this.appendEvent({ type: "session_stopped", cycle: this.memory.cycle, completedThisRun: completed, reason: signal.aborted ? "aborted" : "cycle_limit_reached" }); await this.saveMemory(); this.controller = null; }
    return { completedThisRun: completed, totalCycles: this.memory.cycle, totalRuntimeMs: Math.round(this.memory.totalRuntimeMs), memoryFile: this.memoryFile, journalFile: this.journalFile };
  }
  stop() { this.controller?.abort(); }
}

async function main() { const arg = process.argv.find(x => x.startsWith("--cycles=")); const maxCycles = arg ? Number(arg.split("=")[1]) : 5; const omega = new OmegaEternal(); const result = await omega.run({ maxCycles, cycleDelayMs: 100, onCycle: event => process.stdout.write(`Cycle ${event.cycle} recorded: ${event.id}\n`) }); process.stdout.write(JSON.stringify(result, null, 2) + "\n"); }
if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) main().catch(error => { process.stderr.write(`OMEGA ERROR: ${error.stack ?? error.message}\n`); process.exitCode = 1; });