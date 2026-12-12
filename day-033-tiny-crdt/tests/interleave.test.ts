import { describe, expect, it } from "vitest";
import { ALGOS, countRuns, interleaveTable, makeDoc, owner, runScenario } from "../src/interleave.ts";

describe("interleaving experiment", () => {
  it("counts runs between the brackets", () => {
    expect(countRuns("[aaBBc]")).toBe(3);
    expect(countRuns("[]")).toBe(0);
    expect(owner("q")).toBe(0);
    expect(owner("Q")).toBe(1);
    expect(owner("7")).toBe(2);
    expect(owner("[")).toBe(-1);
  });

  it("Fugue never interleaves, in any scenario", () => {
    for (const sc of ["forward", "backward", "mixed", "three-forward"] as const) {
      for (let seed = 1; seed <= 5; seed++) {
        const t = runScenario("Fugue", sc, 12, seed);
        expect(t.runs).toBe(sc === "three-forward" ? 3 : 2);
      }
    }
  });

  it("RGA keeps forward runs whole but fully interleaves backward typing", () => {
    expect(runScenario("RGA", "forward", 10).runs).toBe(2);
    expect(runScenario("RGA", "backward", 10).runs).toBe(20);
    expect(runScenario("RGA", "backward", 4).text).toBe("[DdCcBbAa]");
  });

  it("Logoot interleaves even forward typing", () => {
    let sum = 0;
    for (let seed = 1; seed <= 10; seed++) sum += runScenario("Logoot", "forward", 20, seed).runs;
    expect(sum / 10).toBeGreaterThan(2.5);
  });

  it("Yjs agrees with Fugue character for character on these scenarios", () => {
    for (const sc of ["forward", "backward", "mixed", "three-forward"] as const) {
      expect(runScenario("Yjs", sc, 9).text).toBe(runScenario("Fugue", sc, 9).text);
    }
  });

  it("builds the whole table", () => {
    const rows = interleaveTable(5, 3);
    expect(rows).toHaveLength(16);
    expect(new Set(rows.map((r) => r.algo))).toEqual(new Set(ALGOS));
    for (const r of rows) {
      expect(r.meanRuns).toBeGreaterThanOrEqual(r.ideal);
      expect(r.meanRuns).toBeLessThanOrEqual(r.worst);
    }
    expect(makeDoc("Yjs", "c", 1).name).toBe("Yjs");
  });
});
