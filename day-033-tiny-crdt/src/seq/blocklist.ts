// An ordered list of items, tombstones included, split into blocks that each
// count their visible items. It finds the k-th visible item, an item's
// position and its neighbours without walking the whole document, which is
// what lets the text CRDTs replay a few hundred thousand edits quickly.

export interface Entry {
  deleted: boolean;
  blk: Block<Entry> | null;
}

export interface Block<T> {
  items: T[];
  visible: number;
  index: number;
}

export class BlockList<T extends Entry> {
  private blocks: Block<T>[] = [];
  private total = 0;
  private visibleCount = 0;
  private readonly maxBlock: number;

  constructor(maxBlock = 512) {
    if (maxBlock < 2) throw new Error("block size must be at least 2");
    this.maxBlock = maxBlock;
  }

  get length(): number {
    return this.total;
  }

  get visibleLength(): number {
    return this.visibleCount;
  }

  get blockCount(): number {
    return this.blocks.length;
  }

  private blockOf(item: T): Block<T> {
    const b = item.blk as Block<T> | null;
    if (!b) throw new Error("item is not in this list");
    return b;
  }

  /** The k-th visible item, counting from 0. */
  kthVisible(k: number): T {
    if (k < 0 || k >= this.visibleCount) throw new RangeError(`index ${k} out of range 0..${this.visibleCount - 1}`);
    for (const b of this.blocks) {
      if (k < b.visible) {
        for (const it of b.items) {
          if (!it.deleted) {
            if (k === 0) return it;
            k--;
          }
        }
      }
      k -= b.visible;
    }
    /* c8 ignore next */
    throw new Error("visible counts are out of sync");
  }

  /** How many visible items come before `item`. */
  visibleIndexOf(item: T): number {
    const b = this.blockOf(item);
    let n = 0;
    for (let i = 0; i < b.index; i++) n += this.blocks[i]!.visible;
    for (const it of b.items) {
      if (it === item) return n;
      if (!it.deleted) n++;
    }
    /* c8 ignore next */
    throw new Error("item is missing from its block");
  }

  next(item: T): T | undefined {
    const b = this.blockOf(item);
    const i = b.items.indexOf(item);
    if (i + 1 < b.items.length) return b.items[i + 1];
    return this.blocks[b.index + 1]?.items[0];
  }

  prev(item: T): T | undefined {
    const b = this.blockOf(item);
    const i = b.items.indexOf(item);
    if (i > 0) return b.items[i - 1];
    const pb = this.blocks[b.index - 1];
    return pb?.items[pb.items.length - 1];
  }

  first(): T | undefined {
    return this.blocks[0]?.items[0];
  }

  last(): T | undefined {
    const b = this.blocks[this.blocks.length - 1];
    return b?.items[b.items.length - 1];
  }

  private place(b: Block<T>, pos: number, item: T): void {
    b.items.splice(pos, 0, item);
    item.blk = b as Block<Entry>;
    if (!item.deleted) {
      b.visible++;
      this.visibleCount++;
    }
    this.total++;
    if (b.items.length > this.maxBlock) this.split(b);
  }

  private split(b: Block<T>): void {
    const half = b.items.length >> 1;
    const moved = b.items.splice(half);
    const nb: Block<T> = { items: moved, visible: 0, index: b.index + 1 };
    for (const it of moved) {
      it.blk = nb as Block<Entry>;
      if (!it.deleted) nb.visible++;
    }
    b.visible -= nb.visible;
    this.blocks.splice(b.index + 1, 0, nb);
    this.renumber(b.index + 1);
  }

  private renumber(from: number): void {
    for (let i = from; i < this.blocks.length; i++) this.blocks[i]!.index = i;
  }

  /** Insert right after `ref`, or at the very start when `ref` is null. */
  insertAfter(ref: T | null, item: T): void {
    if (ref === null) {
      if (this.blocks.length === 0) this.blocks.push({ items: [], visible: 0, index: 0 });
      this.place(this.blocks[0]!, 0, item);
      return;
    }
    const b = this.blockOf(ref);
    this.place(b, b.items.indexOf(ref) + 1, item);
  }

  /** Insert right before `ref`, or at the very end when `ref` is null. */
  insertBefore(ref: T | null, item: T): void {
    if (ref === null) {
      if (this.blocks.length === 0) this.blocks.push({ items: [], visible: 0, index: 0 });
      const b = this.blocks[this.blocks.length - 1]!;
      this.place(b, b.items.length, item);
      return;
    }
    const b = this.blockOf(ref);
    this.place(b, b.items.indexOf(ref), item);
  }

  /** Insert keeping the list sorted by `cmp`; returns nothing, ties go after. */
  insertSorted(item: T, cmp: (a: T, b: T) => number): void {
    const bs = this.blocks;
    if (bs.length === 0) return this.insertAfter(null, item);
    // Last block whose first item is <= item.
    let lo = 0;
    let hi = bs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (cmp(bs[mid]!.items[0]!, item) <= 0) lo = mid;
      else hi = mid - 1;
    }
    const b = bs[lo]!;
    let l = 0;
    let h = b.items.length;
    while (l < h) {
      const m = (l + h) >> 1;
      if (cmp(b.items[m]!, item) <= 0) l = m + 1;
      else h = m;
    }
    this.place(b, l, item);
  }

  markDeleted(item: T): void {
    if (item.deleted) return;
    item.deleted = true;
    this.blockOf(item).visible--;
    this.visibleCount--;
  }

  remove(item: T): void {
    const b = this.blockOf(item);
    b.items.splice(b.items.indexOf(item), 1);
    if (!item.deleted) {
      b.visible--;
      this.visibleCount--;
    }
    item.blk = null;
    this.total--;
    if (b.items.length === 0) {
      this.blocks.splice(b.index, 1);
      this.renumber(b.index);
    }
  }

  *[Symbol.iterator](): IterableIterator<T> {
    for (const b of this.blocks) yield* b.items;
  }

  /** Checks every block's count; for tests. */
  check(): void {
    let total = 0;
    let visible = 0;
    this.blocks.forEach((b, i) => {
      if (b.index !== i) throw new Error(`block ${i} has index ${b.index}`);
      if (b.items.length === 0) throw new Error(`block ${i} is empty`);
      let v = 0;
      for (const it of b.items) {
        if (it.blk !== (b as Block<Entry>)) throw new Error("item points at the wrong block");
        if (!it.deleted) v++;
      }
      if (v !== b.visible) throw new Error(`block ${i} counts ${b.visible} visible, has ${v}`);
      total += b.items.length;
      visible += v;
    });
    if (total !== this.total || visible !== this.visibleCount) throw new Error("list totals are out of sync");
  }
}
