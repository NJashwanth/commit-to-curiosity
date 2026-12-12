import { describe, expect, it } from "vitest";
import fc from "fast-check";
import {
  LamportClock,
  VectorClock,
  compareIds,
  compareStamps,
  dotKey,
  parseDotKey,
} from "../src/clock.ts";
import { Rng } from "../src/prng.ts";

describe("Rng", () => {
  it("is reproducible from a seed and stays in range", () => {
    const a = new Rng(7);
    const b = new Rng(7);
    for (let i = 0; i < 1000; i++) {
      const x = a.next();
      expect(x).toBe(b.next());
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
    const r = new Rng(1);
    const seen = new Set<number>();
    for (let i = 0; i < 500; i++) {
      const n = r.int(3, 6);
      expect(n).toBeGreaterThanOrEqual(3);
      expect(n).toBeLessThanOrEqual(6);
      seen.add(n);
    }
    expect(seen.size).toBe(4);
  });

  it("picks, shuffles and flips coins", () => {
    const r = new Rng(3);
    expect(["x"]).toContain(r.pick(["x"]));
    expect(() => r.pick([])).toThrow();
    const xs = r.shuffle([1, 2, 3, 4, 5, 6, 7, 8]);
    expect([...xs].sort()).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    let heads = 0;
    for (let i = 0; i < 2000; i++) if (r.chance(0.25)) heads++;
    expect(heads).toBeGreaterThan(400);
    expect(heads).toBeLessThan(600);
  });
});

describe("dots and stamps", () => {
  it("round-trips dot keys, including replica ids with colons", () => {
    expect(parseDotKey(dotKey({ replica: "a:b", counter: 12 }))).toEqual({ replica: "a:b", counter: 12 });
    expect(() => parseDotKey("nocolon")).toThrow();
    expect(() => parseDotKey("a:0")).toThrow();
    expect(() => parseDotKey("a:x")).toThrow();
  });

  it("orders stamps by time then replica", () => {
    expect(compareStamps({ time: 1, replica: "b" }, { time: 2, replica: "a" })).toBeLessThan(0);
    expect(compareStamps({ time: 2, replica: "a" }, { time: 2, replica: "b" })).toBeLessThan(0);
    expect(compareStamps({ time: 2, replica: "b" }, { time: 2, replica: "b" })).toBe(0);
    expect(compareIds("b", "a")).toBe(1);
  });

  it("Lamport clocks tick past anything observed", () => {
    const c = new LamportClock("a");
    expect(c.tick()).toEqual({ time: 1, replica: "a" });
    c.observe(10);
    c.observe(3);
    expect(c.tick().time).toBe(11);
  });
});

describe("VectorClock", () => {
  it("compares happens-before and concurrency", () => {
    const a = VectorClock.from({ x: 1, y: 2 });
    const b = VectorClock.from({ x: 1, y: 3 });
    const c = VectorClock.from({ x: 2, y: 1 });
    expect(a.compare(b)).toBe("before");
    expect(b.compare(a)).toBe("after");
    expect(a.compare(c)).toBe("concurrent");
    expect(a.compare(a.clone())).toBe("equal");
    expect(new VectorClock().compare(new VectorClock())).toBe("equal");
  });

  it("merges to the pointwise max and prints sorted", () => {
    const a = VectorClock.from({ y: 2, x: 1 });
    a.merge(VectorClock.from({ x: 4, z: 1 }));
    expect(a.toJSON()).toEqual({ x: 4, y: 2, z: 1 });
    expect(a.toString()).toBe("{x:4, y:2, z:1}");
    expect(a.increment("y")).toBe(3);
    a.set("z", 0);
    expect(a.replicas()).toEqual(["x", "y"]);
  });

  it("merge is a join: commutative, associative, idempotent (property)", () => {
    const vcArb = fc.dictionary(fc.constantFrom("a", "b", "c", "d"), fc.integer({ min: 0, max: 20 }));
    fc.assert(
      fc.property(vcArb, vcArb, vcArb, (x, y, z) => {
        const join = (p: VectorClock, q: VectorClock) => {
          const r = p.clone();
          r.merge(q);
          return r;
        };
        const X = VectorClock.from(x);
        const Y = VectorClock.from(y);
        const Z = VectorClock.from(z);
        expect(join(X, Y).toJSON()).toEqual(join(Y, X).toJSON());
        expect(join(join(X, Y), Z).toJSON()).toEqual(join(X, join(Y, Z)).toJSON());
        expect(join(X, X).toJSON()).toEqual(X.toJSON());
        expect(join(X, Y).dominates(X)).toBe(true);
      }),
      { numRuns: 500 },
    );
  });
});
