// Logoot (Weiss, Urso and Molli 2009). Every character carries a position
// identifier from a dense total order: a list of (digit, site, counter)
// levels compared like words in a dictionary. To insert between two
// characters you allocate a fresh identifier between theirs, so there is no
// reference to resolve and deletes can drop the character entirely.
//
// The price is interleaving. Two people typing at the same spot draw their
// identifiers from the same gap, so their characters shuffle together.

import type { ReplicaId } from "../clock.ts";
import type { Rng } from "../prng.ts";
import { BlockList, type Entry } from "./blocklist.ts";
import { type TextCRDT, checkIndex } from "./types.ts";

export interface Level {
  digit: number;
  site: string;
  counter: number;
}
export type Position = Level[];

export type LogootOp = { type: "ins"; pos: Position; ch: string } | { type: "del"; pos: Position };

export const BASE = 1 << 16;
export const BOUNDARY = 16;

function compareLevel(a: Level, b: Level): number {
  if (a.digit !== b.digit) return a.digit - b.digit;
  if (a.site !== b.site) return a.site < b.site ? -1 : 1;
  return a.counter - b.counter;
}

export function comparePositions(a: Position, b: Position): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const c = compareLevel(a[i]!, b[i]!);
    if (c !== 0) return c;
  }
  return a.length - b.length;
}

const ZERO: Level = { digit: 0, site: "", counter: 0 };

/**
 * Allocates a position strictly between p and q (p < q; null means the
 * start or the end of the document). Digits are picked at random within
 * BOUNDARY of the lower neighbour, Logoot's boundary strategy, which keeps
 * identifiers short for left-to-right typing.
 */
export function allocate(p: Position | null, q: Position | null, site: string, counter: number, rng: Rng): Position {
  const lower = p ?? [];
  const out: Position = [];
  let lowerTight = true; // out equals lower's prefix so far
  let upperTight = q !== null; // out equals q's prefix so far
  for (let d = 0; ; d++) {
    const L = lowerTight ? lower[d] : undefined;
    const U = upperTight ? q![d] : undefined;
    const lo = L ? L.digit : 0;
    const hi = U ? U.digit : BASE;
    if (hi - lo > 1) {
      const top = Math.min(hi - 1, lo + BOUNDARY);
      out.push({ digit: rng.int(lo + 1, top), site, counter });
      return out;
    }
    if (L) {
      out.push(L);
      upperTight = upperTight && compareLevel(L, U!) === 0;
    } else {
      // lower has ended (or is already below us), and U leaves no digit
      // free above zero. A zero level with an empty site sits below every
      // allocated level, so it gets under U and frees the next level.
      out.push(ZERO);
      lowerTight = false;
      upperTight = upperTight && compareLevel(ZERO, U!) === 0;
    }
  }
}

interface Node extends Entry {
  pos: Position;
  ch: string;
}

const posKey = (p: Position) => p.map((l) => `${l.digit}.${l.site}.${l.counter}`).join("/");

export class Logoot implements TextCRDT<LogootOp> {
  readonly name = "Logoot";
  readonly replica: ReplicaId;
  private counter = 0;
  private readonly rng: Rng;
  private readonly list = new BlockList<Node>();
  private readonly byPos = new Map<string, Node>();

  constructor(replica: ReplicaId, rng: Rng) {
    if (replica === "") throw new Error("Logoot site ids must not be empty");
    this.replica = replica;
    this.rng = rng;
  }

  private static cmp = (a: Node, b: Node) => comparePositions(a.pos, b.pos);

  insertChar(index: number, ch: string): LogootOp {
    checkIndex(index, this.list.visibleLength);
    const left = index === 0 ? null : this.list.kthVisible(index - 1);
    const right = left ? this.list.next(left) : this.list.first();
    const pos = allocate(left?.pos ?? null, right?.pos ?? null, this.replica, ++this.counter, this.rng);
    const node: Node = { pos, ch, deleted: false, blk: null };
    this.byPos.set(posKey(pos), node);
    this.list.insertAfter(left, node);
    return { type: "ins", pos, ch };
  }

  deleteChar(index: number): LogootOp {
    checkIndex(index, this.list.visibleLength - 1);
    const node = this.list.kthVisible(index);
    const k = posKey(node.pos);
    this.list.remove(node);
    this.byPos.delete(k);
    return { type: "del", pos: node.pos };
  }

  apply(op: LogootOp): boolean {
    const k = posKey(op.pos);
    if (op.type === "del") {
      // With causal delivery a delete always follows its insert, so a
      // missing character was already deleted. No tombstones are kept;
      // the delivery layer filters duplicate messages.
      const node = this.byPos.get(k);
      if (!node) return false;
      this.list.remove(node);
      this.byPos.delete(k);
      return true;
    }
    if (this.byPos.has(k)) return false;
    const node: Node = { pos: op.pos, ch: op.ch, deleted: false, blk: null };
    this.byPos.set(k, node);
    this.list.insertSorted(node, Logoot.cmp);
    return true;
  }

  text(): string {
    let s = "";
    for (const n of this.list) s += n.ch;
    return s;
  }

  length(): number {
    return this.list.visibleLength;
  }

  storedItems(): number {
    return this.list.length;
  }

  /** Mean number of levels per identifier, a measure of metadata growth. */
  meanDepth(): number {
    let sum = 0;
    for (const n of this.list) sum += n.pos.length;
    return this.list.length ? sum / this.list.length : 0;
  }

  check(): void {
    this.list.check();
    let prev: Node | undefined;
    for (const n of this.list) {
      if (prev && comparePositions(prev.pos, n.pos) >= 0) throw new Error("positions are out of order");
      prev = n;
    }
  }
}
