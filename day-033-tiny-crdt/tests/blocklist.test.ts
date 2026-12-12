import { describe, expect, it } from "vitest";
import { BlockList, type Entry } from "../src/seq/blocklist.ts";
import { Rng } from "../src/prng.ts";

interface Item extends Entry {
  v: number;
}
const item = (v: number): Item => ({ v, deleted: false, blk: null });

describe("BlockList", () => {
  it("rejects a tiny block size and reports bad items", () => {
    expect(() => new BlockList(1)).toThrow();
    const l = new BlockList<Item>(4);
    expect(l.first()).toBeUndefined();
    expect(l.last()).toBeUndefined();
    expect(() => l.next(item(1))).toThrow(/not in this list/);
    expect(() => l.kthVisible(0)).toThrow(RangeError);
  });

  it("matches an array model through random edits with small blocks", () => {
    const rng = new Rng(11);
    const l = new BlockList<Item>(4);
    const model: Item[] = [];
    for (let step = 0; step < 3000; step++) {
      const r = rng.next();
      if (model.length === 0 || r < 0.45) {
        const it = item(step);
        const at = rng.int(0, model.length);
        if (rng.chance(0.5)) l.insertAfter(at === 0 ? null : model[at - 1]!, it);
        else l.insertBefore(at === model.length ? null : model[at]!, it);
        model.splice(at, 0, it);
      } else if (r < 0.7) {
        const at = rng.int(0, model.length - 1);
        l.markDeleted(model[at]!);
        l.markDeleted(model[at]!); // twice is a no-op
      } else {
        const at = rng.int(0, model.length - 1);
        l.remove(model[at]!);
        model.splice(at, 1);
      }
      if (step % 50 === 0) l.check();
    }
    l.check();
    expect([...l].map((x) => x.v)).toEqual(model.map((x) => x.v));
    const vis = model.filter((x) => !x.deleted);
    expect(l.visibleLength).toBe(vis.length);
    expect(l.length).toBe(model.length);
    expect(l.blockCount).toBeGreaterThan(5);
    vis.forEach((x, k) => {
      expect(l.kthVisible(k)).toBe(x);
      expect(l.visibleIndexOf(x)).toBe(k);
    });
    for (let i = 0; i < model.length; i++) {
      expect(l.next(model[i]!)).toBe(model[i + 1]);
      expect(l.prev(model[i]!)).toBe(model[i - 1]);
    }
    expect(l.first()).toBe(model[0]);
    expect(l.last()).toBe(model[model.length - 1]);
  });

  it("inserts in sorted order across many blocks", () => {
    const rng = new Rng(5);
    const l = new BlockList<Item>(3);
    const vals: number[] = [];
    for (let i = 0; i < 500; i++) {
      const v = rng.int(0, 200);
      vals.push(v);
      l.insertSorted(item(v), (a, b) => a.v - b.v);
    }
    l.check();
    expect([...l].map((x) => x.v)).toEqual(vals.sort((a, b) => a - b));
  });

  it("catches broken counts in check()", () => {
    const l = new BlockList<Item>(4);
    const a = item(1);
    l.insertAfter(null, a);
    a.deleted = true; // behind the list's back
    expect(() => l.check()).toThrow(/visible/);
  });
});
