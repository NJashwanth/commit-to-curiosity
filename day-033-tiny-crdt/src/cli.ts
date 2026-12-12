#!/usr/bin/env node
// tcrdt: run the experiments from the command line.
//
//   tcrdt demo                       two people edit offline, then sync
//   tcrdt interleave [--length 8] [--seeds 20]
//   tcrdt sim [--algo all] [--seeds 20] [--ticks 2000] [--replicas 4]
//             [--drop 0.1] [--dup 0.05] [--no-causal]
//   tcrdt state [--seeds 20]         gossip of PN counters and OR-Sets
//   tcrdt trace [--keystrokes 260000] [--seed 1] [--file trace.json]
//               [--algo all]

import { pathToFileURL } from "node:url";
import { ALGOS, type Algo, SCENARIOS, type Scenario, interleaveTable, makeDoc } from "./interleave.ts";
import { DEFAULT_SIM, simulate, simulateState } from "./net/sim.ts";
import { deleteText, insertText } from "./seq/types.ts";
import { loadTrace, replay, synthTrace } from "./trace.ts";

type Out = (line: string) => void;

export interface Args {
  cmd: string;
  flags: Map<string, string>;
}

export function parseArgs(argv: string[]): Args {
  const [cmd = "help", ...rest] = argv;
  const flags = new Map<string, string>();
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i]!;
    if (!a.startsWith("--")) throw new Error(`unexpected argument ${a}`);
    const name = a.slice(2);
    const next = rest[i + 1];
    if (next === undefined || next.startsWith("--")) flags.set(name, "true");
    else {
      flags.set(name, next);
      i++;
    }
  }
  return { cmd, flags };
}

function num(flags: Map<string, string>, name: string, fallback: number): number {
  const v = flags.get(name);
  if (v === undefined) return fallback;
  const n = Number(v);
  if (!Number.isFinite(n)) throw new Error(`--${name} needs a number, got ${v}`);
  return n;
}

function algos(flags: Map<string, string>): Algo[] {
  const v = flags.get("algo") ?? "all";
  if (v === "all") return ALGOS;
  const picked = v.split(",").map((s) => ALGOS.find((a) => a.toLowerCase() === s.toLowerCase()));
  if (picked.some((a) => !a)) throw new Error(`--algo takes ${ALGOS.join(", ")} or all`);
  return picked as Algo[];
}

/** Left-aligned first column, right-aligned numbers. */
export function table(headers: string[], rows: (string | number)[][]): string[] {
  const cells = [headers, ...rows.map((r) => r.map(String))];
  const widths = headers.map((_, c) => Math.max(...cells.map((r) => r[c]!.length)));
  const fmt = (r: string[]) => r.map((x, c) => (c === 0 ? x.padEnd(widths[c]!) : x.padStart(widths[c]!))).join("  ");
  return [fmt(cells[0]!), widths.map((w) => "-".repeat(w)).join("  "), ...cells.slice(1).map(fmt)];
}

function demo(out: Out): void {
  out('Alice and Bob share "Hello world". Offline, Alice makes it "Hello, wonderful world"');
  out('and Bob makes it "Hello world!!" and deletes "Hello ". Then they sync.\n');
  for (const algo of ALGOS) {
    const alice = makeDoc(algo, "a", 1);
    const bob = makeDoc(algo, "b", 1);
    for (const op of insertText(alice, 0, "Hello world")) bob.apply(op);
    const fromAlice = [...insertText(alice, 5, ","), ...insertText(alice, 7, "wonderful ")];
    const fromBob = [...insertText(bob, 11, "!!"), ...deleteText(bob, 0, 6)];
    const a1 = alice.text();
    const b1 = bob.text();
    for (const op of fromBob) alice.apply(op);
    for (const op of fromAlice) bob.apply(op);
    const same = alice.text() === bob.text() ? "same on both" : "DIVERGED";
    out(`${algo.padEnd(7)} Alice "${a1}"  Bob "${b1}"  ->  "${alice.text()}" (${same})`);
  }
}

function interleave(out: Out, flags: Map<string, string>): void {
  const length = num(flags, "length", 8);
  const seeds = num(flags, "seeds", 20);
  out(`Each writer types ${length} characters between "[" and "]" without seeing the others.`);
  out(`Runs = how many pieces the writers' text ends up in (mean over ${seeds} seeds).\n`);
  const rows = interleaveTable(length, seeds);
  for (const sc of Object.keys(SCENARIOS) as Scenario[]) {
    out(`${sc}: ${SCENARIOS[sc].describe}`);
    const mine = rows.filter((r) => r.scenario === sc);
    for (const line of table(
      ["algo", "runs", "ideal", "worst", "seed 1 result"],
      mine.map((r) => [r.algo, r.meanRuns.toFixed(1), r.ideal, r.worst, r.example]),
    ))
      out("  " + line);
    out("");
  }
}

function sim(out: Out, flags: Map<string, string>): void {
  const seeds = num(flags, "seeds", 20);
  const causal = !flags.has("no-causal");
  const cfg = {
    ticks: num(flags, "ticks", DEFAULT_SIM.ticks),
    replicas: num(flags, "replicas", DEFAULT_SIM.replicas),
    drop: num(flags, "drop", DEFAULT_SIM.drop),
    duplicate: num(flags, "dup", DEFAULT_SIM.duplicate),
    causal,
  };
  out(
    `${seeds} seeds x ${cfg.ticks} ticks, ${cfg.replicas} replicas, drop ${cfg.drop}, duplicate ${cfg.duplicate}, ` +
      `random delays and partitions, ${causal ? "causal delivery" : "NO causal delivery"}\n`,
  );
  const rows: (string | number)[][] = [];
  for (const algo of algos(flags)) {
    let converged = 0;
    let crashed = 0;
    let edits = 0;
    let sent = 0;
    let dropped = 0;
    let parts = 0;
    let checks = 0;
    let violations = 0;
    let pending = 0;
    const t0 = performance.now();
    for (let seed = 1; seed <= seeds; seed++) {
      const r = simulate({ ...cfg, algo, seed });
      if (r.converged) converged++;
      if (r.crashed) crashed++;
      edits += r.edits;
      sent += r.sent;
      dropped += r.dropped;
      parts += r.partitions;
      checks += r.secChecks;
      violations += r.secViolations;
      pending = Math.max(pending, r.maxPending);
    }
    rows.push([
      algo,
      `${converged}/${seeds}`,
      crashed,
      `${violations}/${checks}`,
      edits,
      sent,
      dropped,
      parts,
      pending,
      `${((performance.now() - t0) / 1000).toFixed(1)} s`,
    ]);
  }
  for (const line of table(
    ["algo", "converged", "crashed", "SEC broken", "edits", "messages", "dropped", "partitions", "max held", "time"],
    rows,
  ))
    out(line);
  out("\nSEC broken = pairs of replicas that had delivered the same ops but showed different text.");
}

function state(out: Out, flags: Map<string, string>): void {
  const seeds = num(flags, "seeds", 20);
  let ok = 0;
  let exact = 0;
  let merges = 0;
  for (let s = 1; s <= seeds; s++) {
    const r = simulateState(s);
    if (r.converged) ok++;
    if (r.counter === r.expectedCounter) exact++;
    merges += r.merges;
  }
  out(`PN counter + OR-Set gossip, 30% of states lost, the rest late and out of order:`);
  out(`converged ${ok}/${seeds}, counter exact ${exact}/${seeds}, ${merges} merges`);
}

function trace(out: Out, flags: Map<string, string>): void {
  const file = flags.get("file");
  const tr = file ? loadTrace(file) : synthTrace(num(flags, "seed", 1), num(flags, "keystrokes", 260_000));
  const dels = tr.edits.filter((e) => e[1] > 0).length;
  out(`Trace: ${tr.name}, ${tr.edits.length} edits (${dels} deletes), final text ${tr.finalText.length} chars\n`);
  const rows: (string | number)[][] = [];
  for (const algo of algos(flags)) {
    const r = replay(algo, tr);
    const rate = (ms: number) => `${Math.round(r.ops / (ms / 1000) / 1000)}k`;
    rows.push([
      algo,
      r.ok ? "yes" : "NO",
      `${Math.round(r.localMs)} ms`,
      rate(r.localMs),
      `${Math.round(r.remoteMs)} ms`,
      rate(r.remoteMs),
      r.stored,
      r.extra,
    ]);
  }
  for (const line of table(["algo", "matches", "local", "ops/s", "remote", "ops/s", "items kept", "notes"], rows))
    out(line);
}

const HELP = `tcrdt: CRDT experiments

  demo         two people edit "Hello world" offline, then sync, in each algorithm
  interleave   do concurrent runs of typing stay in one piece? [--length 8] [--seeds 20]
  sim          hostile network convergence test [--algo all] [--seeds 20] [--ticks 2000]
               [--replicas 4] [--drop 0.1] [--dup 0.05] [--no-causal]
  state        gossip test for the state-based counter and set [--seeds 20]
  trace        replay a long editing trace [--keystrokes 260000] [--seed 1]
               [--file trace.json] [--algo all]

Algorithms: ${ALGOS.join(", ")}`;

export function main(argv: string[], out: Out = console.log): number {
  try {
    const { cmd, flags } = parseArgs(argv);
    switch (cmd) {
      case "demo":
        demo(out);
        return 0;
      case "interleave":
        interleave(out, flags);
        return 0;
      case "sim":
        sim(out, flags);
        return 0;
      case "state":
        state(out, flags);
        return 0;
      case "trace":
        trace(out, flags);
        return 0;
      case "help":
      case "--help":
        out(HELP);
        return 0;
      default:
        out(`unknown command ${cmd}\n\n${HELP}`);
        return 2;
    }
  } catch (e) {
    out(`error: ${(e as Error).message}`);
    return 1;
  }
}

/* c8 ignore next 3 */
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = main(process.argv.slice(2));
}
