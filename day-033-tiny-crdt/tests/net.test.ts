import { describe, expect, it } from "vitest";
import { VectorClock } from "../src/clock.ts";
import { CausalReplica, type Message } from "../src/net/causal.ts";
import { simulate, simulateState } from "../src/net/sim.ts";
import { ALGOS } from "../src/interleave.ts";

describe("CausalReplica", () => {
  it("holds messages back until their causes arrive, and delivers each once", () => {
    const got: string[] = [];
    const a = new CausalReplica<string>("a", () => {});
    const b = new CausalReplica<string>("b", (p) => got.push(`b:${p}`));
    const c = new CausalReplica<string>("c", (p) => got.push(p));
    const m1 = a.broadcast("a1");
    const m2 = a.broadcast("a2");
    b.receive(m1);
    const m3 = b.broadcast("b1 (saw a1)");
    // c gets b's message first, then a2, then a1: nothing can go until a1.
    c.receive(m3);
    c.receive(m2);
    expect(got).toEqual(["b:a1"]);
    expect(c.pendingCount()).toBe(2);
    c.receive(m1);
    expect(got.slice(1)).toEqual(["a1", "b1 (saw a1)", "a2"]);
    expect(c.clock.toJSON()).toEqual({ a: 2, b: 1 });
    c.receive(m2);
    c.receive(m1);
    c.receive(c.broadcast("own"));
    expect(c.stats.duplicates).toBe(3);
    expect(c.stats.delivered).toBe(3);
    expect(c.stats.maxPending).toBe(3);
  });

  it("drops a duplicate that is still pending", () => {
    const a = new CausalReplica<number>("a", () => {});
    const b = new CausalReplica<number>("b", () => {});
    a.broadcast(1);
    const m2: Message<number> = a.broadcast(2);
    b.receive(m2);
    b.receive(m2);
    expect(b.pendingCount()).toBe(1);
    expect(b.stats.duplicates).toBe(1);
  });

  it("lists what a peer is missing", () => {
    const a = new CausalReplica<number>("a", () => {});
    a.broadcast(1);
    a.broadcast(2);
    a.broadcast(3);
    expect(a.missingFor(VectorClock.from({ a: 1 })).map((m) => m.payload)).toEqual([2, 3]);
    expect(a.missingFor(a.clock)).toEqual([]);
  });
});

describe("network simulator", () => {
  for (const algo of ALGOS) {
    it(`${algo} converges with drops, duplicates, reordering and partitions`, () => {
      for (let seed = 1; seed <= 4; seed++) {
        const r = simulate({ algo, seed, ticks: 800 });
        expect(r.crashed).toBeNull();
        expect(r.converged).toBe(true);
        expect(r.secViolations).toBe(0);
        expect(r.dropped).toBeGreaterThan(0);
        expect(r.resent).toBeGreaterThan(0);
      }
    });
  }

  it("survives a very lossy network with long partitions", () => {
    const r = simulate({ algo: "Fugue", seed: 9, ticks: 1500, drop: 0.5, duplicate: 0.3, partitionRate: 0.01, partitionLength: 400, replicas: 5 });
    expect(r.converged).toBe(true);
    expect(r.partitions).toBeGreaterThan(0);
    expect(r.maxPending).toBeGreaterThan(10);
  });

  it("without causal delivery RGA and Fugue fail, Logoot diverges and Yjs copes", () => {
    for (const algo of ["RGA", "Fugue"] as const) {
      const r = simulate({ algo, seed: 1, ticks: 600, causal: false });
      expect(r.crashed).toMatch(/causal order/);
      expect(r.converged).toBe(false);
    }
    let diverged = 0;
    let violations = 0;
    for (let seed = 1; seed <= 4; seed++) {
      const r = simulate({ algo: "Logoot", seed, ticks: 800, causal: false });
      if (!r.converged) diverged++;
      violations += r.secViolations;
    }
    expect(diverged).toBeGreaterThan(0);
    expect(violations).toBeGreaterThan(0);
    const y = simulate({ algo: "Yjs", seed: 2, ticks: 600, causal: false });
    expect(y.converged).toBe(true);
  });

  it("state-based CRDTs converge on gossip with no buffering at all", () => {
    for (let seed = 1; seed <= 6; seed++) {
      const r = simulateState(seed, 4, 1500, 0.4);
      expect(r.converged).toBe(true);
      expect(r.counter).toBe(r.expectedCounter);
      expect(r.merges).toBeGreaterThan(100);
    }
  });
});
