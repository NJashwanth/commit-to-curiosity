// Differential fuzzer: generates random, valid WebAssembly modules full of
// typed expression trees, runs every function under Node's engine (V8) and
// under `twasm batch`, and checks that results and traps agree.
//   node oracle/fuzz.mjs [--modules N] [--seed S] [--twasm PATH] [--keep]
import { mkdirSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const opts = { modules: 200, seed: 1, twasm: './twasm', keep: false, funcs: 8, calls: 12 };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i].replace(/^--/, '');
  if (a === 'keep') opts.keep = true;
  else opts[a] = isNaN(Number(process.argv[i + 1])) ? process.argv[++i] : Number(process.argv[++i]);
}

// ---- deterministic randomness (xorshift32) ----
let state = opts.seed >>> 0 || 1;
const rnd = () => { state ^= state << 13; state >>>= 0; state ^= state >>> 17; state ^= state << 5; return (state >>>= 0) / 2 ** 32; };
const int = (n) => Math.floor(rnd() * n);
const pick = (xs) => xs[int(xs.length)];
const chance = (p) => rnd() < p;

// ---- binary encoding ----
const uleb = (v) => { const out = []; v = BigInt(v); do { let b = Number(v & 0x7fn); v >>= 7n; if (v) b |= 0x80; out.push(b); } while (v); return out; };
const sleb = (v) => {
  const out = []; v = BigInt(v);
  for (;;) {
    const b = Number(v & 0x7fn); v >>= 7n;
    if ((v === 0n && !(b & 0x40)) || (v === -1n && b & 0x40)) { out.push(b); return out; }
    out.push(b | 0x80);
  }
};
const vec = (items) => [...uleb(items.length), ...items.flat()];
const section = (id, body) => [id, ...uleb(body.length), ...body];
const str = (s) => [...uleb(s.length), ...Buffer.from(s)];
const T = { i: 0x7f, I: 0x7e, f: 0x7d, F: 0x7c };

const bitsF32 = (x) => { const b = Buffer.alloc(4); b.writeUInt32LE(x >>> 0); return [...b]; };
const bitsF64 = (x) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt.asUintN(64, x)); return [...b]; };

// interesting constants, as bit patterns
const CONST = {
  i: [0, 1, -1, 2, 3, 7, 31, 32, 33, 255, 0x7fffffff, -0x80000000, 65535, 65536, -2, 100],
  I: [0n, 1n, -1n, 2n, 63n, 64n, 65n, 0x7fffffffffffffffn, -0x8000000000000000n, 0xffffffffn, 0x100000000n, -2n],
  f: [0, 0x80000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40200000, 0xbfc00000, 0x4f000000, 0xcf000000,
      0x4f800000, 0x5f000000, 0xdf000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x00000001, 0x7f7fffff, 0x501502f9],
  F: [0n, 0x8000000000000000n, 0x3ff0000000000000n, 0xbff0000000000000n, 0x3fe0000000000000n, 0x4004000000000000n,
      0xc1e0000000000000n, 0x41e0000000000000n, 0x41f0000000000000n, 0x43e0000000000000n, 0xc3e0000000000000n,
      0x43f0000000000000n, 0x7ff0000000000000n, 0xfff0000000000000n, 0x7ff8000000000000n, 1n,
      0x7fefffffffffffffn, 0x41dfffffffc00000n, 0xc1e0000000200000n],
};
const randConst = (t) => {
  if (chance(0.7)) return pick(CONST[t]);
  if (t === 'i') return (rnd() * 2 ** 32) | 0;
  if (t === 'I') return BigInt.asIntN(64, (BigInt(int(2 ** 32)) << 32n) | BigInt(int(2 ** 32)));
  if (t === 'f') { const v = new Float32Array([(rnd() - 0.5) * 10 ** int(12)]); return new Uint32Array(v.buffer)[0]; }
  const v = new Float64Array([(rnd() - 0.5) * 10 ** int(20)]); return new BigUint64Array(v.buffer)[0];
};
const constOp = (t, v) => t === 'i' ? [0x41, ...sleb(v)] : t === 'I' ? [0x42, ...sleb(v)]
  : t === 'f' ? [0x43, ...bitsF32(v)] : [0x44, ...bitsF64(v)];

// ---- instructions by type ----
// [opcode bytes, params, result]
const ops = [];
const def = (code, sig) => { const [p, r] = sig.split('>'); ops.push({ code: Array.isArray(code) ? code : [code], p, r }); };
'45:i>i 67:i>i 68:i>i 69:i>i c0:i>i c1:i>i 50:I>i a7:I>i'.split(' ').forEach((s) => { const [c, g] = s.split(':'); def(parseInt(c, 16), g); });
for (let c = 0x46; c <= 0x4f; c++) def(c, 'ii>i');
for (let c = 0x51; c <= 0x5a; c++) def(c, 'II>i');
for (let c = 0x5b; c <= 0x60; c++) def(c, 'ff>i');
for (let c = 0x61; c <= 0x66; c++) def(c, 'FF>i');
for (let c = 0x6a; c <= 0x78; c++) def(c, 'ii>i');
for (let c = 0x79; c <= 0x7b; c++) def(c, 'I>I');
for (let c = 0x7c; c <= 0x8a; c++) def(c, 'II>I');
for (let c = 0x8b; c <= 0x91; c++) def(c, 'f>f');
for (let c = 0x92; c <= 0x97; c++) def(c, 'ff>f');
for (let c = 0x99; c <= 0x9f; c++) def(c, 'F>F');
for (let c = 0xa0; c <= 0xa5; c++) def(c, 'FF>F');
'a8:f>i a9:f>i aa:F>i ab:F>i ac:i>I ad:i>I ae:f>I af:f>I b0:F>I b1:F>I b2:i>f b3:i>f b4:I>f b5:I>f b6:F>f b7:i>F b8:i>F b9:I>F ba:I>F bb:f>F be:i>f bf:I>F c2:I>I c3:I>I c4:I>I'
  .split(' ').forEach((s) => { const [c, g] = s.split(':'); def(parseInt(c, 16), g); });
// saturating truncations (0xFC prefix)
['f>i', 'f>i', 'F>i', 'F>i', 'f>I', 'f>I', 'F>I', 'F>I'].forEach((g, k) => def([0xfc, k], g));
const byResult = { i: [], I: [], f: [], F: [] };
for (const o of ops) byResult[o.r].push(o);

const LOADS = { i: [[0x28, 2], [0x2c, 0], [0x2d, 0], [0x2e, 1], [0x2f, 1]], I: [[0x29, 3], [0x30, 0], [0x31, 0], [0x32, 1], [0x33, 1], [0x34, 2], [0x35, 2]], f: [[0x2a, 2]], F: [[0x2b, 3]] };
const STORES = { i: [[0x36, 2], [0x3a, 0], [0x3b, 1]], I: [[0x37, 3], [0x3c, 0], [0x3d, 1], [0x3e, 2]] };

// ---- expression generator ----
// Bit-revealing operations (reinterpret, copysign) see a NaN only after it is
// replaced by a canonical one, because engines may choose NaN payloads freely.
function gen(ctx, t, depth) {
  const leaf = depth <= 0 || chance(0.25);
  if (leaf) {
    const ps = ctx.params.map((p, k) => [p, k]).filter(([p]) => p === t);
    if (ps.length && chance(0.6)) return [0x20, ...uleb(pick(ps)[1])];
    return constOp(t, randConst(t));
  }
  const d = depth - 1;
  const roll = rnd();
  if (roll < 0.5) {
    let o = pick(byResult[t]);
    return [...o.p.split('').flatMap((p) => gen(ctx, p, d)), ...o.code];
  }
  if (roll < 0.58) return [...gen(ctx, t, d), ...gen(ctx, t, d), ...gen(ctx, 'i', d), 0x1b]; // select
  if (roll < 0.66) // if/else with a result
    return [...gen(ctx, 'i', d), 0x04, T[t], ...gen(ctx, t, d), 0x05, ...gen(ctx, t, d), 0x0b];
  if (roll < 0.72) // block with an early exit carrying a value
    return [0x02, T[t], ...gen(ctx, t, d), ...gen(ctx, 'i', d), 0x0d, 0, 0x1a, ...gen(ctx, t, d), 0x0b];
  if (roll < 0.78) { // load from a masked or raw address
    const [op, align] = pick(LOADS[t]);
    const addr = chance(0.85) ? [...gen(ctx, 'i', d), 0x41, ...sleb(0xfff), 0x71] : gen(ctx, 'i', d);
    return [...addr, op, align, ...uleb(int(4) * 4)];
  }
  if (roll < 0.83 && (t === 'i' || t === 'I')) { // store, then the value
    const st = pick(['i', 'I']);
    const [op, align] = pick(STORES[st]);
    return [0x02, T[t], 0x41, ...sleb(int(4096)), ...gen(ctx, st, d), op, align, 0, ...gen(ctx, t, d), 0x0b];
  }
  if (roll < 0.87) { // tee into a scratch local, then use it twice
    const s = ctx.scratch[t];
    return [...gen(ctx, t, d), 0x22, ...uleb(s), 0x20, ...uleb(s), ...pick(byResult[t].filter((o) => o.p === t + t)).code];
  }
  if (roll < 0.9 && (t === 'i' || t === 'I')) { // reinterpret a canonicalized float
    const ft = t === 'i' ? 'f' : 'F', s = ctx.scratch[ft];
    const nan = ft === 'f' ? constOp('f', 0x7fc00000) : constOp('F', 0x7ff8000000000000n);
    return [...gen(ctx, ft, d), 0x22, ...uleb(s), ...nan, 0x20, ...uleb(s), 0x20, ...uleb(s), ft === 'f' ? 0x5b : 0x61,
      0x1b, t === 'i' ? 0xbc : 0xbd];
  }
  if (roll < 0.93 && ctx.index > 0) { // call an earlier function of the right result type
    const cands = ctx.sigs.slice(0, ctx.index).map((s, k) => [s, k]).filter(([s]) => s.r === t);
    if (cands.length) {
      const [s, k] = pick(cands);
      return [...s.p.split('').flatMap((p) => gen(ctx, p, d)), 0x10, ...uleb(k)];
    }
  }
  if (roll < 0.96 && !ctx.inLoop) { // a bounded loop that accumulates into a scratch local
    const s = ctx.scratch.loop, acc = ctx.scratch[t];
    ctx.inLoop = true;
    const init = gen(ctx, t, d), step = gen(ctx, t, d);
    ctx.inLoop = false;
    return [...init, 0x21, ...uleb(acc), 0x41, ...sleb(1 + int(5)), 0x21, ...uleb(s),
      0x02, 0x40, 0x03, 0x40,
      0x20, ...uleb(acc), ...step, ...pick(byResult[t].filter((o) => o.p === t + t)).code, 0x21, ...uleb(acc),
      0x20, ...uleb(s), 0x41, 1, 0x6b, 0x22, ...uleb(s), 0x0d, 0, 0x0b, 0x0b, 0x20, ...uleb(acc)];
  }
  return [0x3f, 0, ...(t === 'i' ? [] : t === 'I' ? [0xad] : t === 'f' ? [0xb3] : [0xb8])]; // memory.size
}

function makeModule() {
  const sigs = [];
  for (let k = 0; k < opts.funcs; k++) {
    const np = int(4);
    sigs.push({ p: Array.from({ length: np }, () => pick('iIfF')).join(''), r: pick('iiIIfF') });
  }
  const types = sigs.map((s) => [0x60, ...vec(s.p.split('').map((c) => [T[c]])), 1, T[s.r]]);
  const codes = sigs.map((s, index) => {
    const n = s.p.length;
    const ctx = { params: s.p.split(''), sigs, index, scratch: { i: n, I: n + 1, f: n + 2, F: n + 3, loop: n + 4 } };
    const body = gen(ctx, s.r, 2 + int(5));
    const fn = [...vec([[1, T.i], [1, T.I], [1, T.f], [1, T.F], [1, T.i]]), ...body, 0x0b];
    return [...uleb(fn.length), ...fn];
  });
  const exportsSec = sigs.map((_, k) => [...str(`f${k}`), 0, ...uleb(k)]);
  const data = [0, 0x41, 0, 0x0b, ...vec(Array.from({ length: 64 }, () => [int(256)]))];
  const bytes = new Uint8Array([
    0, 0x61, 0x73, 0x6d, 1, 0, 0, 0,
    ...section(1, vec(types)),
    ...section(3, vec(sigs.map((_, k) => uleb(k)))),
    ...section(5, vec([[0, 1]])),
    ...section(7, vec(exportsSec)),
    ...section(10, vec(codes)),
    ...section(11, vec([data])),
  ]);
  return { bytes, sigs };
}

// ---- running both engines ----
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
const f64 = new Float64Array(1), u64 = new BigUint64Array(f64.buffer);
function argFor(t) {
  // never pass a NaN: the JS boundary does not have to keep its bits
  for (;;) {
    const v = randConst(t);
    if (t === 'f') { u32[0] = v; if (!isNaN(f32[0])) return { js: f32[0], bits: String(v >>> 0) }; }
    else if (t === 'F') { u64[0] = BigInt.asUintN(64, v); if (!isNaN(f64[0])) return { js: f64[0], bits: String(u64[0]) }; }
    else if (t === 'I') return { js: BigInt.asIntN(64, BigInt(v)), bits: String(BigInt.asUintN(64, BigInt(v))) };
    else return { js: v | 0, bits: String(v >>> 0) };
  }
}
function show(t, v) {
  if (t === 'i') return String(v >>> 0);
  if (t === 'I') return String(BigInt.asUintN(64, v));
  if (t === 'f') { f32[0] = v; return isNaN(f32[0]) ? 'nan' : String(u32[0]); }
  f64[0] = v; return isNaN(f64[0]) ? 'nan' : String(u64[0]);
}
function trapName(e) {
  const m = String(e.message);
  if (/divide by zero|remainder by zero/.test(m)) return 'div_zero';
  if (/divide result unrepresentable/.test(m)) return 'int_overflow';
  if (/float unrepresentable/.test(m)) return 'conv'; // V8 uses one message for NaN and out of range
  if (/memory access out of bounds/.test(m)) return 'oob_memory';
  if (/unreachable/.test(m)) return 'unreachable';
  if (/call stack/i.test(m)) return 'stack';
  return `other(${m})`;
}
const same = (ours, theirs) => ours === theirs
  || (theirs === 'trap conv' && (ours === 'trap int_overflow' || ours === 'trap invalid_conv'));

mkdirSync('build/fuzz', { recursive: true });
let calls = 0, traps = 0, mismatches = 0, opsTotal = 0;
const t0 = Date.now();
for (let m = 0; m < opts.modules; m++) {
  const { bytes, sigs: fsigs } = makeModule();
  opsTotal += bytes.length;
  let inst;
  try { inst = new WebAssembly.Instance(new WebAssembly.Module(bytes)); }
  catch (e) { console.error(`module ${m}: V8 rejected it: ${e.message}`); writeFileSync(`build/fuzz/bad_${m}.wasm`, bytes); process.exit(1); }
  const lines = [], expected = [];
  for (let k = 0; k < opts.funcs; k++) {
    for (let c = 0; c < opts.calls; c++) {
      const s = fsigs[k];
      const args = s.p.split('').map(argFor);
      lines.push([`f${k}`, ...args.map((a) => a.bits)].join(' '));
      try { expected.push(`ok ${show(s.r, inst.exports[`f${k}`](...args.map((a) => a.js)))}`); }
      catch (e) { expected.push(`trap ${trapName(e)}`); traps++; }
    }
  }
  const path = `build/fuzz/case_${m}.wasm`;
  writeFileSync(path, bytes);
  const r = spawnSync(opts.twasm, ['batch', path], { input: lines.join('\n') + '\n', encoding: 'utf8' });
  const got = r.stdout.trimEnd().split('\n');
  if (r.status !== 0 && r.status !== 1) { console.error(`module ${m}: twasm exited ${r.status}\n${r.stderr}`); process.exit(1); }
  for (let i = 0; i < lines.length; i++) {
    calls++;
    if (!same(got[i], expected[i])) {
      mismatches++;
      if (mismatches <= 10) console.log(`MISMATCH ${path}: ${lines[i]}\n  node:  ${expected[i]}\n  twasm: ${got[i]}`);
    }
  }
}
const secs = (Date.now() - t0) / 1000;
console.log(`${opts.modules} modules (${opsTotal} bytes), ${calls} calls, ${traps} traps, ${mismatches} mismatches, ${secs.toFixed(1)} s, seed ${opts.seed}`);
process.exit(mismatches ? 1 : 0);
