import { describe, expect, it } from "vitest";
import fc from "fast-check";
import { LamportClock } from "../src/clock.ts";
import {
  GCounter,
  LWWMap,
  LWWRegister,
  MVRegister,
  ORSet,
  PNCounter,
  type StateCRDT,
  sameState,
} from "../src/state.ts";

const REPLICAS = ["a", "b", "c"] as const;

/** Random op scripts over three replicas, with merges mixed in. */
type Step = { kind: "op"; r: number; x: number } | { kind: "merge"; from: number; to: number };
const stepArb: fc.Arbitrary<Step> = fc.oneof(
  fc.record({ kind: fc.constant("op" as const), r: fc.integer({ min: 0, max: 2 }), x: fc.integer({ min: 0, max: 9 }) }),
  fc.record({
    kind: fc.constant("merge" as const),
    from: fc.integer({ min: 0, max: 2 }),
    to: fc.integer({ min: 0, max: 2 }),
  }),
);

function run<T extends StateCRDT<T>>(make: () => T, op: (s: T, r: string, x: number, i: number) => void, steps: Step[]): T[] {
  const reps = REPLICAS.map(() => make());
  steps.forEach((s, i) => {
    if (s.kind === "op") op(reps[s.r]!, REPLICAS[s.r]!, s.x, i);
    else reps[s.to]!.merge(reps[s.from]!);
  });
  return reps;
}

function joined<T extends StateCRDT<T>>(a: T, b: T): T {
  const c = a.clone();
  c.merge(b);
  return c;
}

function checkLaws<T extends StateCRDT<T>>(name: string, make: () => T, op: (s: T, r: string, x: number, i: number) => void) {
  it(`${name}: merge is commutative, associative and idempotent, and replicas converge`, () => {
    fc.assert(
      fc.property(fc.array(stepArb, { maxLength: 40 }), (steps) => {
        const [x, y, z] = run(make, op, steps) as [T, T, T];
        expect(sameState(joined(x, y), joined(y, x))).toBe(true);
        expect(sameState(joined(joined(x, y), z), joined(x, joined(y, z)))).toBe(true);
        expect(sameState(joined(x, x), x)).toBe(true);
        // Merging an older copy of yourself changes nothing.
        expect(sameState(joined(joined(x, y), x), joined(x, y))).toBe(true);
        // After everyone merges everything, all three are equal.
        const all = joined(joined(x, y), z);
        for (const r of [x, y, z]) r.merge(all);
        expect(sameState(x, y) && sameState(y, z)).toBe(true);
      }),
      { numRuns: 300 },
    );
  });
}

// Lamport clocks shared across a script so LWW stamps are causal per replica.
function lamports() {
  return new Map(REPLICAS.map((r) => [r, new LamportClock(r)]));
}

describe("lattice laws", () => {
  checkLaws("GCounter", () => new GCounter(), (s, r, x) => s.increment(r, x));
  checkLaws("PNCounter", () => new PNCounter(), (s, r, x) => (x % 2 ? s.increment(r, x) : s.decrement(r, x)));
  const clocks = lamports();
  checkLaws("LWWRegister", () => new LWWRegister<number>(), (s, r, x, i) => {
    const c = clocks.get(r as "a")!;
    c.observe(i);
    s.set(x, c.tick());
  });
  checkLaws("MVRegister", () => new MVRegister<number>(), (s, r, x) => s.set(r, x));
  checkLaws("ORSet", () => new ORSet(), (s, r, x) => (x < 6 ? s.add(r, `e${x % 4}`) : s.remove(`e${x % 4}`)));
  checkLaws("LWWMap", () => new LWWMap<number>(), (s, r, x, i) => {
    const c = clocks.get(r as "a")!;
    c.observe(i);
    if (x < 7) s.set(`k${x % 3}`, x, c.tick());
    else s.delete(`k${x % 3}`, c.tick());
  });
});

describe("counters", () => {
  it("GCounter sums increments and rejects shrinking", () => {
    const a = new GCounter();
    const b = new GCounter();
    a.increment("a", 3);
    b.increment("b");
    b.increment("b", 2);
    a.merge(b);
    a.merge(b);
    expect(a.value()).toBe(6);
    expect(() => a.increment("a", -1)).toThrow();
    expect(() => a.increment("a", 1.5)).toThrow();
  });

  it("PNCounter counts the true total once every replica has merged", () => {
    fc.assert(
      fc.property(fc.array(fc.tuple(fc.integer({ min: 0, max: 2 }), fc.integer({ min: -5, max: 5 }))), (ops) => {
        const reps = REPLICAS.map(() => new PNCounter());
        let total = 0;
        for (const [r, d] of ops) {
          if (d >= 0) reps[r]!.increment(REPLICAS[r]!, d);
          else reps[r]!.decrement(REPLICAS[r]!, -d);
          total += d;
          reps[(r + 1) % 3]!.merge(reps[r]!);
        }
        const all = new PNCounter();
        for (const r of reps) all.merge(r);
        expect(all.value()).toBe(total);
      }),
    );
  });
});

describe("registers", () => {
  it("LWW keeps the greatest stamp, with replica id as tiebreak", () => {
    const a = new LWWRegister<string>();
    expect(a.value()).toBeUndefined();
    expect(a.toJSON()).toBeNull();
    a.set("old", { time: 1, replica: "a" });
    a.set("new", { time: 2, replica: "a" });
    a.set("stale", { time: 1, replica: "z" });
    expect(a.value()).toBe("new");
    const b = new LWWRegister<string>();
    b.set("tie", { time: 2, replica: "b" });
    a.merge(b);
    expect(a.value()).toBe("tie");
    expect(a.timestamp()).toEqual({ time: 2, replica: "b" });
    a.merge(new LWWRegister<string>());
    expect(a.value()).toBe("tie");
  });

  it("MV keeps concurrent writes and a later write replaces them", () => {
    const a = new MVRegister<string>();
    const b = new MVRegister<string>();
    a.set("a", "red");
    b.set("b", "blue");
    a.merge(b);
    expect(a.values()).toEqual(["red", "blue"]);
    a.set("a", "purple");
    b.merge(a);
    expect(b.values()).toEqual(["purple"]);
    b.merge(b.clone());
    expect(b.values()).toEqual(["purple"]);
  });
});

describe("ORSet", () => {
  it("add wins over a concurrent remove", () => {
    const a = new ORSet();
    const b = new ORSet();
    a.add("a", "milk");
    b.merge(a);
    b.remove("milk"); // b saw a's add and removes it
    a.add("a", "milk"); // concurrently, a adds it again
    a.merge(b);
    b.merge(a);
    expect(a.values()).toEqual(["milk"]);
    expect(b.has("milk")).toBe(true);
  });

  it("an observed remove sticks, and re-adding works", () => {
    const a = new ORSet();
    const b = new ORSet();
    a.add("a", "eggs");
    a.add("a", "jam");
    b.merge(a);
    b.remove("eggs");
    a.merge(b);
    expect(a.values()).toEqual(["jam"]);
    // An old copy that still has eggs cannot bring them back.
    const stale = new ORSet();
    stale.add("a", "eggs");
    a.merge(stale);
    expect(a.has("eggs")).toBe(false);
    b.add("b", "eggs");
    a.merge(b);
    expect(a.values()).toEqual(["eggs", "jam"]);
  });

  it("matches a sequential set when there is no concurrency", () => {
    fc.assert(
      fc.property(fc.array(fc.tuple(fc.boolean(), fc.integer({ min: 0, max: 5 }), fc.integer({ min: 0, max: 2 }))), (ops) => {
        const reps = REPLICAS.map(() => new ORSet());
        const model = new Set<string>();
        let last = 0;
        for (const [add, x, r] of ops) {
          // Hand the latest state to the next writer first: no concurrency.
          reps[r]!.merge(reps[last]!);
          const e = `x${x}`;
          if (add) {
            reps[r]!.add(REPLICAS[r]!, e);
            model.add(e);
          } else {
            reps[r]!.remove(e);
            model.delete(e);
          }
          last = r;
        }
        expect(reps[last]!.values()).toEqual([...model].sort());
      }),
    );
  });
});

describe("LWWMap", () => {
  it("sets, deletes and resolves by stamp", () => {
    const a = new LWWMap<number>();
    const b = new LWWMap<number>();
    a.set("x", 1, { time: 1, replica: "a" });
    b.set("x", 2, { time: 2, replica: "b" });
    b.set("y", 5, { time: 1, replica: "b" });
    a.delete("y", { time: 3, replica: "a" });
    a.merge(b);
    expect(a.get("x")).toBe(2);
    expect(a.get("y")).toBeUndefined();
    expect(a.get("nope")).toBeUndefined();
    expect(a.entries()).toEqual([["x", 2]]);
    expect(a.toJSON()).toEqual({
      x: { value: 2, stamp: { time: 2, replica: "b" } },
      y: { value: "<deleted>", stamp: { time: 3, replica: "a" } },
    });
  });
});
