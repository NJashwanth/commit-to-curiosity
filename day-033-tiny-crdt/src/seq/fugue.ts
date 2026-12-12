// Fugue (Weidner and Kleppmann, "The Art of the Fugue", 2023). Characters
// form a tree: each one is a left or right child of another, and the text is
// an in-order walk (left children, the node, right children, siblings sorted
// by id). A new character becomes a right child of the character to its
// left, unless that one already has right children; then it becomes a left
// child of the next character. That rule keeps two people's runs of typing
// from interleaving, whether they type forwards or backwards.

import { type Dot, type ReplicaId, compareIds, dotKey } from "../clock.ts";
import { BlockList, type Entry } from "./blocklist.ts";
import { type TextCRDT, checkIndex } from "./types.ts";

export type Side = "L" | "R";
export type FugueOp =
  | { type: "ins"; id: Dot; parent: Dot | null; side: Side; ch: string }
  | { type: "del"; id: Dot };

interface Node extends Entry {
  id: Dot | null; // null for the root
  ch: string;
  left: Node[];
  right: Node[];
  depth: number;
}

function compareDots(a: Dot, b: Dot): number {
  return compareIds(a.replica, b.replica) || a.counter - b.counter;
}

function insertSibling(list: Node[], node: Node): number {
  let i = list.length;
  while (i > 0 && compareDots(list[i - 1]!.id!, node.id!) > 0) i--;
  list.splice(i, 0, node);
  return i;
}

function firstOf(n: Node): Node {
  while (n.left.length) n = n.left[0]!;
  return n;
}

function lastOf(n: Node): Node {
  while (n.right.length) n = n.right[n.right.length - 1]!;
  return n;
}

export class Fugue implements TextCRDT<FugueOp> {
  readonly name = "Fugue";
  readonly replica: ReplicaId;
  private counter = 0;
  private readonly root: Node = { id: null, ch: "", left: [], right: [], deleted: true, blk: null, depth: 0 };
  private readonly list = new BlockList<Node>();
  private readonly byId = new Map<string, Node>();

  constructor(replica: ReplicaId) {
    this.replica = replica;
  }

  insertChar(index: number, ch: string): FugueOp {
    checkIndex(index, this.list.visibleLength);
    const leftOrigin = index === 0 ? this.root : this.list.kthVisible(index - 1);
    const id: Dot = { replica: this.replica, counter: ++this.counter };
    let op: FugueOp;
    if (leftOrigin.right.length === 0) {
      op = { type: "ins", id, parent: leftOrigin.id, side: "R", ch };
    } else {
      // The next node in the walk: the first node of leftOrigin's first
      // right subtree. It has no left children yet.
      const rightOrigin = firstOf(leftOrigin.right[0]!);
      op = { type: "ins", id, parent: rightOrigin.id, side: "L", ch };
    }
    this.apply(op);
    return op;
  }

  deleteChar(index: number): FugueOp {
    checkIndex(index, this.list.visibleLength - 1);
    const node = this.list.kthVisible(index);
    this.list.markDeleted(node);
    return { type: "del", id: node.id! };
  }

  apply(op: FugueOp): boolean {
    const k = dotKey(op.id);
    if (op.type === "del") {
      const node = this.byId.get(k);
      if (!node) throw new Error(`delete of unknown ${k}: ops must arrive in causal order`);
      if (node.deleted) return false;
      this.list.markDeleted(node);
      return true;
    }
    if (this.byId.has(k)) return false;
    const parent = op.parent === null ? this.root : this.byId.get(dotKey(op.parent));
    if (!parent) throw new Error(`insert under unknown ${dotKey(op.parent!)}: ops must arrive in causal order`);
    const node: Node = { id: op.id, ch: op.ch, left: [], right: [], deleted: false, blk: null, depth: parent.depth + 1 };
    if (op.side === "R") {
      const i = insertSibling(parent.right, node);
      const before = i === 0 ? parent : lastOf(parent.right[i - 1]!);
      this.list.insertAfter(before === this.root ? null : before, node);
    } else {
      const sibs = parent.left;
      const i = insertSibling(sibs, node);
      const after = i === sibs.length - 1 ? parent : firstOf(sibs[i + 1]!);
      this.list.insertBefore(after, node);
    }
    this.byId.set(k, node);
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

  /** Deepest node in the tree; sequential typing makes long right chains. */
  maxDepth(): number {
    let d = 0;
    for (const n of this.list) if (n.depth > d) d = n.depth;
    return d;
  }

  /** Checks that the list order is exactly the tree's in-order walk. */
  check(): void {
    this.list.check();
    const walk: Node[] = [];
    const stack: [Node, boolean][] = [[this.root, false]];
    while (stack.length) {
      const [n, expanded] = stack.pop()!;
      if (expanded) {
        if (n !== this.root) walk.push(n);
        continue;
      }
      for (let i = n.right.length - 1; i >= 0; i--) stack.push([n.right[i]!, false]);
      stack.push([n, true]);
      for (let i = n.left.length - 1; i >= 0; i--) stack.push([n.left[i]!, false]);
    }
    const listed = [...this.list];
    if (walk.length !== listed.length || walk.some((n, i) => n !== listed[i])) {
      throw new Error("list order differs from the tree walk");
    }
  }
}
