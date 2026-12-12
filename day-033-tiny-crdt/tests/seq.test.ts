import { describe, expect, it } from "vitest";
import fc from "fast-check";
import { Rng } from "../src/prng.ts";
import { Rga } from "../src/seq/rga.ts";
import { Fugue } from "../src/seq/fugue.ts";
import { YjsText } from "../src/seq/yjs-doc.ts";
import { BASE, Logoot, allocate, comparePositions, type Position } from "../src/seq/logoot.ts";
import { type TextCRDT, deleteText, insertText } from "../src/seq/types.ts";
import { roundsConverge } from "./helpers.ts";

type Maker = (id: string) => TextCRDT<unknown> & { check(): void };
export const MAKERS: Record<string, Maker> = {
  RGA: (id) => new Rga(id),
  Logoot: (id) => new Logoot(id, new Rng(id.charCodeAt(0) * 7919)),
  Fugue: (id) => new Fugue(id),
  Yjs: (id) => new YjsText(id, id.charCodeAt(0)),
};

for (const [name, make] of Object.entries(MAKERS)) {
  describe(name, () => {
    it("edits like a string on one replica (property)", () => {
      fc.assert(
        fc.property(
          fc.array(fc.tuple(fc.boolean(), fc.nat(), fc.constantFrom(..."xyz12")), { maxLength: 120 }),
          (ops) => {
            const doc = make("a");
            let model = "";
            for (const [ins, at, ch] of ops) {
              if (ins || model.length === 0) {
                const i = at % (model.length + 1);
                doc.insertChar(i, ch);
                model = model.slice(0, i) + ch + model.slice(i);
              } else {
                const i = at % model.length;
                doc.deleteChar(i);
                model = model.slice(0, i) + model.slice(i + 1);
              }
            }
            expect(doc.text()).toBe(model);
            expect(doc.length()).toBe(model.length);
            doc.check();
          },
        ),
        { numRuns: 200 },
      );
    });

    it("converges under concurrent edits from three replicas", () => {
      for (let seed = 1; seed <= 40; seed++) {
        const docs = roundsConverge(make, seed, 15);
        for (const d of docs) (d as ReturnType<Maker>).check();
      }
    });

    it("rejects bad indexes, ignores duplicates and needs causal order", () => {
      const a = make("a");
      const b = make("b");
      expect(() => a.insertChar(1, "x")).toThrow(RangeError);
      expect(() => a.deleteChar(0)).toThrow(RangeError);
      const ops = insertText(a, 0, "hey");
      for (const op of ops) expect(b.apply(op)).toBe(true);
      expect(b.apply(ops[1]!)).toBe(false);
      const del = deleteText(a, 1, 2);
      expect(a.text()).toBe("h");
      for (const op of del) expect(b.apply(op)).toBe(true);
      expect(b.apply(del[0]!)).toBe(false);
      expect(b.text()).toBe("h");
      expect(b.storedItems()).toBeGreaterThanOrEqual(1);
      expect(a.name).toBe(name);
      expect(a.replica).toBe("a");
    });
  });
}

describe("RGA specifics", () => {
  it("throws on ops that arrive before their causes", () => {
    const a = new Rga("a");
    const [x, y] = insertText(a, 0, "xy");
    const b = new Rga("b");
    expect(() => b.apply(y!)).toThrow(/causal/);
    expect(() => b.apply({ type: "del", id: x!.id as never })).toThrow(/causal/);
  });

  it("orders concurrent inserts at the same spot by stamp, later first", () => {
    const a = new Rga("a");
    const b = new Rga("b");
    b.apply(a.insertChar(0, "_"));
    const oa = a.insertChar(1, "A"); // stamp 2@a
    const ob = b.insertChar(1, "B"); // stamp 2@b: same time, b wins the tie
    a.apply(ob);
    b.apply(oa);
    expect(a.text()).toBe("_BA");
    expect(b.text()).toBe("_BA");
    // A later insert after "_" by a, who has now seen both, goes first.
    b.apply(a.insertChar(1, "C"));
    expect(b.text()).toBe("_CBA");
  });

  it("keeps tombstones", () => {
    const a = new Rga("a");
    insertText(a, 0, "abc");
    deleteText(a, 0, 3);
    expect(a.text()).toBe("");
    expect(a.storedItems()).toBe(3);
  });
});

describe("Logoot allocation", () => {
  const rng = new Rng(9);
  const lvl = (digit: number, site = "s", counter = 1) => ({ digit, site, counter });

  it("allocates strictly between its neighbours, including tight corners", () => {
    const cases: [Position | null, Position | null][] = [
      [null, null],
      [null, [lvl(1)]],
      [null, [lvl(0, "", 0), lvl(1)]],
      [[lvl(5)], [lvl(6)]],
      [[lvl(5, "a")], [lvl(5, "b")]],
      [[lvl(5)], [lvl(5), lvl(1)]],
      [[lvl(5), lvl(BASE - 1)], [lvl(6)]],
      [[lvl(BASE - 1)], null],
    ];
    for (const [p, q] of cases) {
      for (let i = 0; i < 50; i++) {
        const x = allocate(p, q, "me", i + 1, rng);
        if (p) expect(comparePositions(p, x)).toBeLessThan(0);
        if (q) expect(comparePositions(x, q)).toBeLessThan(0);
      }
    }
  });

  it("stays ordered when hammered at the front, middle and end", () => {
    for (const where of ["front", "end", "same"] as const) {
      const doc = new Logoot("a", new Rng(3));
      for (let i = 0; i < 2000; i++) {
        const n = doc.length();
        doc.insertChar(where === "front" ? 0 : where === "end" ? n : Math.min(n, 7), "x");
      }
      doc.check();
      expect(doc.meanDepth()).toBeGreaterThan(where === "end" ? 0.99 : 1.5);
    }
    expect(new Logoot("z", new Rng(1)).meanDepth()).toBe(0);
    expect(() => new Logoot("", new Rng(1))).toThrow();
  });

  it("deletes characters for good: no tombstones", () => {
    const a = new Logoot("a", new Rng(1));
    insertText(a, 0, "abc");
    deleteText(a, 0, 3);
    expect(a.storedItems()).toBe(0);
  });
});

describe("Fugue specifics", () => {
  it("throws on ops that arrive before their causes", () => {
    const a = new Fugue("a");
    const [, y] = insertText(a, 0, "xy");
    const b = new Fugue("b");
    expect(() => b.apply(y!)).toThrow(/causal/);
    expect(() => b.apply({ type: "del", id: { replica: "a", counter: 1 } })).toThrow(/causal/);
  });

  it("builds a right chain for forward typing and left children for backward typing", () => {
    const f = new Fugue("a");
    insertText(f, 0, "abcd");
    expect(f.maxDepth()).toBe(4);
    const g = new Fugue("a");
    for (const ch of "dcba") g.insertChar(0, ch);
    expect(g.text()).toBe("abcd");
    g.check();
    // Typing in the middle of a word after the cursor moved there.
    const h = new Fugue("a");
    insertText(h, 0, "ac");
    h.insertChar(1, "b");
    expect(h.text()).toBe("abc");
    h.check();
  });

  it("keeps concurrent forward runs apart", () => {
    const a = new Fugue("a");
    const b = new Fugue("b");
    b.apply(a.insertChar(0, "_"));
    const oa = insertText(a, 1, "abc");
    const ob = insertText(b, 1, "XYZ");
    for (const o of ob) a.apply(o);
    for (const o of oa) b.apply(o);
    expect(a.text()).toBe("_abcXYZ");
    expect(b.text()).toBe(a.text());
    a.check();
    b.check();
  });

  it("check() notices a list that disagrees with the tree", () => {
    const f = new Fugue("a");
    insertText(f, 0, "ab");
    const list = (f as unknown as { list: { remove(n: unknown): void; insertAfter(r: unknown, n: unknown): void; first(): unknown } }).list;
    const first = list.first();
    list.remove(first);
    expect(() => f.check()).toThrow(/tree walk/);
    list.insertAfter(null, first);
    f.check();
  });
});
