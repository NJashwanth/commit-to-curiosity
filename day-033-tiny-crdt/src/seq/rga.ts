// RGA, the Replicated Growable Array (Roh et al. 2011). Each character is
// inserted right after a reference character and gets a Lamport stamp. In
// the list, a character's later siblings come first, so a remote insert skips
// every following item with a greater stamp. Deletes leave tombstones.

import { LamportClock, type ReplicaId, type Stamp, compareStamps } from "../clock.ts";
import { BlockList, type Entry } from "./blocklist.ts";
import { type TextCRDT, checkIndex } from "./types.ts";

export type RgaOp =
  | { type: "ins"; id: Stamp; after: Stamp | null; ch: string }
  | { type: "del"; id: Stamp };

interface Node extends Entry {
  id: Stamp;
  ch: string;
}

const key = (s: Stamp) => `${s.time}@${s.replica}`;

export class Rga implements TextCRDT<RgaOp> {
  readonly name = "RGA";
  readonly replica: ReplicaId;
  private readonly clock: LamportClock;
  private readonly list = new BlockList<Node>();
  private readonly byId = new Map<string, Node>();

  constructor(replica: ReplicaId) {
    this.replica = replica;
    this.clock = new LamportClock(replica);
  }

  insertChar(index: number, ch: string): RgaOp {
    checkIndex(index, this.list.visibleLength);
    const ref = index === 0 ? null : this.list.kthVisible(index - 1);
    const op: RgaOp = { type: "ins", id: this.clock.tick(), after: ref ? ref.id : null, ch };
    // Our stamp beats everything we have seen, so it goes right after ref.
    const node: Node = { id: op.id, ch, deleted: false, blk: null };
    this.byId.set(key(op.id), node);
    this.list.insertAfter(ref, node);
    return op;
  }

  deleteChar(index: number): RgaOp {
    checkIndex(index, this.list.visibleLength - 1);
    const node = this.list.kthVisible(index);
    this.list.markDeleted(node);
    return { type: "del", id: node.id };
  }

  apply(op: RgaOp): boolean {
    this.clock.observe(op.id.time);
    if (op.type === "del") {
      const node = this.byId.get(key(op.id));
      if (!node) throw new Error(`delete of unknown ${key(op.id)}: ops must arrive in causal order`);
      if (node.deleted) return false;
      this.list.markDeleted(node);
      return true;
    }
    const k = key(op.id);
    if (this.byId.has(k)) return false;
    let ref: Node | null = null;
    if (op.after) {
      ref = this.byId.get(key(op.after)) ?? null;
      if (!ref) throw new Error(`insert after unknown ${key(op.after)}: ops must arrive in causal order`);
    }
    const node: Node = { id: op.id, ch: op.ch, deleted: false, blk: null };
    let at: Node | null = ref;
    let next = ref ? this.list.next(ref) : this.list.first();
    while (next && compareStamps(next.id, op.id) > 0) {
      at = next;
      next = this.list.next(next);
    }
    this.byId.set(k, node);
    this.list.insertAfter(at, node);
    return true;
  }

  text(): string {
    let s = "";
    for (const n of this.list) if (!n.deleted) s += n.ch;
    return s;
  }

  length(): number {
    return this.list.visibleLength;
  }

  storedItems(): number {
    return this.list.length;
  }

  /** For tests: the block list's own consistency check. */
  check(): void {
    this.list.check();
  }
}
