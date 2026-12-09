// Runs a module under Node's WebAssembly engine (V8) with the same "env"
// imports twasm provides, so the two outputs can be compared byte for byte.
//   node oracle/run.mjs FILE.wasm [--invoke NAME] [ARGS...]
import { readFileSync, writeSync } from 'node:fs';

const argv = process.argv.slice(2);
let invoke = '_start';
const i = argv.indexOf('--invoke');
if (i >= 0) { invoke = argv[i + 1]; argv.splice(i, 2); }
const [file, ...args] = argv;

let memory = null;
const out = (s) => writeSync(1, s);
class Exit { constructor(code) { this.code = code; } }
const env = {
  print_i32: (x) => out(String(x | 0)),
  print_i64: (x) => out(BigInt.asIntN(64, x).toString()),
  putchar: (c) => out(String.fromCharCode(c & 0xff)),
  print_str: (p, n) => out(Buffer.from(memory.buffer, p >>> 0, n >>> 0).toString('latin1')),
  exit: (code) => { throw new Exit(code); },
};

const mod = new WebAssembly.Module(readFileSync(file));
const imports = { env: {} };
for (const im of WebAssembly.Module.imports(mod)) imports.env[im.name] = env[im.name];
try {
  const inst = new WebAssembly.Instance(mod, imports);
  memory = inst.exports.memory;
  const fn = inst.exports[invoke];
  if (!fn) { console.error(`no export ${invoke}`); process.exit(2); }
  const r = fn(...args.map(Number)); // i32, f32 and f64 parameters
  if (r !== undefined) out(`${r}\n`);
} catch (e) {
  if (e instanceof Exit) process.exit(e.code);
  console.error(`trap: ${e.message}`);
  process.exit(1);
}
