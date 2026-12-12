import { describe, expect, it } from "vitest";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { main, parseArgs, table } from "../src/cli.ts";

function run(...argv: string[]): { code: number; text: string } {
  const lines: string[] = [];
  const code = main(argv, (l) => lines.push(l));
  return { code, text: lines.join("\n") };
}

describe("tcrdt CLI", () => {
  it("parses flags", () => {
    const a = parseArgs(["sim", "--seeds", "3", "--no-causal", "--algo", "rga"]);
    expect(a.cmd).toBe("sim");
    expect(Object.fromEntries(a.flags)).toEqual({ seeds: "3", "no-causal": "true", algo: "rga" });
    expect(parseArgs([]).cmd).toBe("help");
  });

  it("formats tables", () => {
    expect(table(["a", "bb"], [["x", 1], ["yyy", 22]])).toEqual(["a    bb", "---  --", "x     1", "yyy  22"]);
  });

  it("runs the demo: every algorithm converges", () => {
    const { code, text } = run("demo");
    expect(code).toBe(0);
    expect(text.match(/same on both/g)).toHaveLength(4);
  });

  it("runs the interleaving table", () => {
    const { code, text } = run("interleave", "--length", "4", "--seeds", "2");
    expect(code).toBe(0);
    expect(text).toContain("[DdCcBbAa]");
    expect(text).toContain("three-forward");
  });

  it("runs the simulator with and without causal delivery", () => {
    const ok = run("sim", "--seeds", "2", "--ticks", "300", "--algo", "fugue,logoot");
    expect(ok.code).toBe(0);
    expect(ok.text).toMatch(/Fugue\s+2\/2/);
    const raw = run("sim", "--seeds", "1", "--ticks", "300", "--algo", "RGA", "--no-causal", "--drop", "0.2", "--dup", "0.1", "--replicas", "3");
    expect(raw.text).toContain("NO causal delivery");
    expect(raw.text).toMatch(/RGA\s+0\/1\s+1/);
  });

  it("runs the state gossip test and the trace replay", () => {
    expect(run("state", "--seeds", "2").text).toContain("converged 2/2, counter exact 2/2");
    const t = run("trace", "--keystrokes", "3000", "--seed", "3");
    expect(t.code).toBe(0);
    expect(t.text.match(/ yes /g)).toHaveLength(4);
    const dir = mkdtempSync(join(tmpdir(), "tcrdt-cli-"));
    const f = join(dir, "t.json");
    writeFileSync(f, JSON.stringify({ edits: [[0, 0, "o", "k"]], finalText: "ok" }));
    expect(run("trace", "--file", f, "--algo", "yjs").text).toContain("t.json");
  });

  it("prints help and reports bad input", () => {
    expect(run("help").text).toContain("Algorithms: RGA, Logoot, Fugue, Yjs");
    expect(run("--help").code).toBe(0);
    expect(run("bogus").code).toBe(2);
    expect(run("sim", "--seeds", "many").text).toContain("needs a number");
    expect(run("sim", "--algo", "nope").text).toContain("--algo takes");
    expect(run("sim", "stray").code).toBe(1);
  });
});
