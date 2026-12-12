import { describe, expect, it } from "vitest";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ALGOS } from "../src/interleave.ts";
import { applyEdits, loadTrace, replay, synthTrace } from "../src/trace.ts";

describe("traces", () => {
  it("synthesizes a reproducible trace with typing, typos, cuts and pastes", () => {
    const a = synthTrace(4, 6000);
    const b = synthTrace(4, 6000);
    expect(a.edits).toEqual(b.edits);
    expect(a.edits).toHaveLength(6000);
    expect(a.finalText).toBe(applyEdits(a.edits));
    const dels = a.edits.filter((e) => e[1] > 0).length;
    expect(dels).toBeGreaterThan(300);
    expect(a.edits.some((e) => e[2].length > 1)).toBe(true);
    expect(a.finalText).toMatch(/^[A-Z]/);
    expect(synthTrace(5, 6000).finalText).not.toBe(a.finalText);
  });

  it("applies edits like string splicing", () => {
    expect(applyEdits([[0, 0, "hello"], [5, 0, " world"], [0, 1, "J"], [5, 6, ""]])).toBe("Jello");
  });

  it("every algorithm replays a trace locally and remotely to the right text", () => {
    const t = synthTrace(2, 8000);
    for (const algo of ALGOS) {
      const r = replay(algo, t);
      expect(r.ok).toBe(true);
      expect(r.finalLength).toBe(t.finalText.length);
      expect(r.ops).toBeGreaterThan(8000);
      if (algo === "Logoot") expect(r.stored).toBe(t.finalText.length);
      else expect(r.stored).toBeGreaterThan(t.finalText.length);
      if (algo !== "RGA") expect(r.extra).not.toBe("");
    }
  });

  it("loads josephg and automerge-perf style trace files", () => {
    const dir = mkdtempSync(join(tmpdir(), "tcrdt-"));
    const jg = join(dir, "jg.json");
    writeFileSync(jg, JSON.stringify({ startContent: "", endContent: "hi!", txns: [{ patches: [[0, 0, "hi"]] }, { patches: [[2, 0, "!"]] }] }));
    const t = loadTrace(jg);
    expect(t.name).toBe("jg.json");
    expect(t.edits).toEqual([[0, 0, "hi"], [2, 0, "!"]]);
    expect(replay("Fugue", t).ok).toBe(true);
    const am = join(dir, "am.json");
    writeFileSync(am, JSON.stringify({ edits: [[0, 0, "a"], [1, 0, "b", "c"], [0, 1]], finalText: "bc" }));
    expect(replay("RGA", loadTrace(am)).ok).toBe(true);
    const bad = join(dir, "bad.json");
    writeFileSync(bad, JSON.stringify({ hello: 1 }));
    expect(() => loadTrace(bad)).toThrow(/not a trace/);
    const start = join(dir, "start.json");
    writeFileSync(start, JSON.stringify({ startContent: "x", endContent: "x", txns: [] }));
    expect(() => loadTrace(start)).toThrow(/start content/);
  });
});
