// The interleaving experiment. Writers start from the same two-character
// document "[]" and, without seeing each other, each type a run of
// characters between the brackets. Then everyone syncs. A good text CRDT
// keeps each writer's run in one piece; a bad one shuffles them together.

import { Rng } from "./prng.ts";
import { Fugue } from "./seq/fugue.ts";
import { Logoot } from "./seq/logoot.ts";
import { Rga } from "./seq/rga.ts";
import type { TextCRDT } from "./seq/types.ts";
import { YjsText } from "./seq/yjs-doc.ts";

export type Scenario = "forward" | "backward" | "mixed" | "three-forward";
export const SCENARIOS: Record<Scenario, { writers: number; describe: string }> = {
  forward: { writers: 2, describe: "two writers type left to right at the same spot" },
  backward: { writers: 2, describe: "two writers type right to left (each key goes before the last)" },
  mixed: { writers: 2, describe: "one types forwards, the other backwards" },
  "three-forward": { writers: 3, describe: "three writers type left to right at the same spot" },
};

export type Algo = "RGA" | "Logoot" | "Fugue" | "Yjs";
export const ALGOS: Algo[] = ["RGA", "Logoot", "Fugue", "Yjs"];

const ALPHABETS = ["abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"];

export function makeDoc(algo: Algo, replica: string, seed: number): TextCRDT<unknown> {
  const index = replica.charCodeAt(0) - 96;
  switch (algo) {
    case "RGA":
      return new Rga(replica);
    case "Logoot":
      return new Logoot(replica, new Rng(seed * 1000 + index));
    case "Fugue":
      return new Fugue(replica);
    case "Yjs":
      return new YjsText(replica, index);
  }
}

export function owner(ch: string): number {
  return ALPHABETS.findIndex((a) => a.includes(ch));
}

/** Number of maximal same-writer runs between the brackets. */
export function countRuns(text: string): number {
  let runs = 0;
  let prev = -2;
  for (const ch of text.slice(1, -1)) {
    const o = owner(ch);
    if (o !== prev) runs++;
    prev = o;
  }
  return runs;
}

export interface Trial {
  text: string;
  runs: number;
}

export function runScenario(algo: Algo, scenario: Scenario, length: number, seed = 1): Trial {
  const { writers } = SCENARIOS[scenario];
  const docs = Array.from({ length: writers }, (_, i) => makeDoc(algo, String.fromCharCode(97 + i), seed));
  const base = [docs[0]!.insertChar(0, "["), docs[0]!.insertChar(1, "]")];
  for (const d of docs.slice(1)) for (const op of base) d.apply(op);
  const outboxes = docs.map((d, w) => {
    const ops: unknown[] = [];
    const backward = scenario === "backward" || (scenario === "mixed" && w === 1);
    for (let i = 0; i < length; i++) {
      const ch = ALPHABETS[w]![i % ALPHABETS[w]!.length]!;
      ops.push(d.insertChar(backward ? 1 : 1 + i, ch));
    }
    return ops;
  });
  docs.forEach((d, i) => outboxes.forEach((ops, j) => j !== i && ops.forEach((op) => d.apply(op))));
  const text = docs[0]!.text();
  for (const d of docs) if (d.text() !== text) throw new Error(`${algo} did not converge on ${scenario}`);
  return { text, runs: countRuns(text) };
}

export interface Row {
  algo: Algo;
  scenario: Scenario;
  ideal: number;
  worst: number;
  meanRuns: number;
  example: string;
}

/** Runs every algorithm on every scenario, averaging over seeds. */
export function interleaveTable(length = 8, seeds = 20): Row[] {
  const rows: Row[] = [];
  for (const scenario of Object.keys(SCENARIOS) as Scenario[]) {
    const { writers } = SCENARIOS[scenario];
    for (const algo of ALGOS) {
      let sum = 0;
      let example = "";
      for (let s = 1; s <= seeds; s++) {
        const t = runScenario(algo, scenario, length, s);
        sum += t.runs;
        if (s === 1) example = t.text;
      }
      rows.push({ algo, scenario, ideal: writers, worst: writers * length, meanRuns: sum / seeds, example });
    }
  }
  return rows;
}
