// Editing traces and the replay benchmark. A trace is a list of single
// keystrokes, [position, deleteCount, inserted text], like the
// automerge-perf trace of a paper being written. Without network access to
// that trace, synthTrace makes a seeded stand-in: someone typing prose with
// typos fixed by backspace, jumps back to add or cut sentences, and pastes.

import { readFileSync } from "node:fs";
import { type Algo, makeDoc } from "./interleave.ts";
import { Rng } from "./prng.ts";
import { BlockList, type Entry } from "./seq/blocklist.ts";
import { Fugue } from "./seq/fugue.ts";
import { Logoot } from "./seq/logoot.ts";
import { YjsText } from "./seq/yjs-doc.ts";
import * as Y from "yjs";

export type Edit = [pos: number, del: number, ins: string];

export interface Trace {
  name: string;
  edits: Edit[];
  finalText: string;
}

const WORDS = (
  "the a of to and in that is for it as with was on be by this are or from at which an " +
  "replica state merge operation document character insert delete clock vector causal order " +
  "network message partition convergence consistency eventual strong commutative idempotent " +
  "associative lattice join sequence identifier tombstone interleaving concurrent editing " +
  "collaborative offline sync peer server latency algorithm proof property invariant"
).split(" ");

interface Ch extends Entry {
  ch: string;
}

/** Applies edits to a block list; used to build and to check traces. */
export function applyEdits(edits: Edit[]): string {
  const list = new BlockList<Ch>();
  for (const [pos, del, ins] of edits) {
    for (let k = 0; k < del; k++) list.remove(list.kthVisible(pos));
    let ref = pos === 0 ? null : list.kthVisible(pos - 1);
    for (const ch of ins) {
      const node: Ch = { ch, deleted: false, blk: null };
      list.insertAfter(ref, node);
      ref = node;
    }
  }
  let s = "";
  for (const n of list) s += n.ch;
  return s;
}

export function synthTrace(seed: number, keystrokes = 260_000): Trace {
  const rng = new Rng(seed);
  const edits: Edit[] = [];
  let len = 0;
  let cursor = 0;
  let pending = "";
  const sentence = () => {
    const n = rng.int(6, 18);
    const ws: string[] = [];
    for (let i = 0; i < n; i++) ws.push(rng.pick(WORDS));
    const s = ws.join(" ");
    return s[0]!.toUpperCase() + s.slice(1) + (rng.chance(0.15) ? ".\n\n" : ". ");
  };
  while (edits.length < keystrokes) {
    const r = rng.next();
    if (len > 200 && r < 0.002) {
      // Jump somewhere earlier to add a thought.
      cursor = rng.int(0, len);
      pending = "";
    } else if (len > 200 && r < 0.0055) {
      // Select a chunk and delete it, one keystroke per character.
      const n = Math.min(rng.int(5, 220), len - 1);
      const at = rng.int(0, len - n);
      for (let k = 0; k < n && edits.length < keystrokes; k++) edits.push([at, 1, ""]);
      len -= n;
      cursor = at;
      continue;
    } else if (len > 0 && r < 0.07) {
      // A typo, then backspace.
      edits.push([cursor, 0, rng.pick([..."qxzjkv"])]);
      edits.push([cursor, 1, ""]);
      continue;
    } else if (r < 0.0705) {
      // Paste a sentence in one go.
      const s = sentence();
      edits.push([cursor, 0, s]);
      len += s.length;
      cursor += s.length;
      continue;
    }
    if (pending === "") pending = sentence();
    edits.push([cursor, 0, pending[0]!]);
    pending = pending.slice(1);
    cursor++;
    len++;
  }
  edits.length = keystrokes;
  return { name: `synthetic (seed ${seed})`, edits, finalText: applyEdits(edits) };
}

/**
 * Loads a trace file: either josephg's editing-traces JSON
 * ({ startContent, endContent, txns: [{ patches: [[pos, del, ins]] }] })
 * or { edits: [[pos, del, ...chars]], finalText } as in automerge-perf.
 */
export function loadTrace(path: string): Trace {
  const raw = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
  const name = path.split("/").pop()!;
  if (Array.isArray(raw.txns)) {
    if (raw.startContent) throw new Error("traces with start content are not supported");
    const edits: Edit[] = [];
    for (const t of raw.txns as { patches: [number, number, string][] }[]) {
      for (const [pos, del, ins] of t.patches) edits.push([pos, del, ins]);
    }
    return { name, edits, finalText: String(raw.endContent) };
  }
  if (Array.isArray(raw.edits)) {
    const edits = (raw.edits as unknown[][]).map((e) => [e[0] as number, e[1] as number, e.slice(2).join("")] as Edit);
    return { name, edits, finalText: String(raw.finalText) };
  }
  throw new Error(`${path} is not a trace this tool knows`);
}

export interface ReplayResult {
  algo: Algo;
  ops: number;
  localMs: number;
  remoteMs: number;
  ok: boolean;
  stored: number;
  finalLength: number;
  extra: string;
}

/**
 * Replays a trace on one replica, recording its ops, then applies every op
 * on a second replica as remote ops. Both must end with the trace's text.
 */
export function replay(algo: Algo, trace: Trace): ReplayResult {
  const a = makeDoc(algo, "a", 1);
  const b = makeDoc(algo, "b", 2);
  const ops: unknown[] = [];
  let t0 = performance.now();
  for (const [pos, del, ins] of trace.edits) {
    for (let k = 0; k < del; k++) ops.push(a.deleteChar(pos));
    let i = pos;
    for (const ch of ins) ops.push(a.insertChar(i++, ch));
  }
  const localMs = performance.now() - t0;
  t0 = performance.now();
  for (const op of ops) b.apply(op);
  const remoteMs = performance.now() - t0;
  const ok = a.text() === trace.finalText && b.text() === trace.finalText;
  let extra = "";
  if (a instanceof Logoot) extra = `mean id depth ${a.meanDepth().toFixed(2)}`;
  if (a instanceof Fugue) extra = `tree depth ${a.maxDepth()}`;
  if (a instanceof YjsText) extra = `snapshot ${(Y.encodeStateAsUpdate(a.doc).length / 1024).toFixed(0)} KiB`;
  return { algo, ops: ops.length, localMs, remoteMs, ok, stored: a.storedItems(), finalLength: a.length(), extra };
}
