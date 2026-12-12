import { Rng } from "../src/prng.ts";
import type { TextCRDT } from "../src/seq/types.ts";

/** One random local edit; returns the op, or null when it did nothing. */
export function randomEdit<Op>(doc: TextCRDT<Op>, rng: Rng, alphabet = "abcdefgh"): Op | null {
  const n = doc.length();
  if (n > 0 && rng.chance(0.3)) return doc.deleteChar(rng.int(0, n - 1));
  return doc.insertChar(rng.int(0, n), rng.pick([...alphabet]));
}

/**
 * Rounds of concurrent editing: in each round every replica makes a few
 * local edits, then everyone gets everyone else's ops, sender by sender in
 * random order. Ops in a round only depend on that sender's own earlier ops
 * and on fully synced earlier rounds, so per-sender order is enough.
 */
export function roundsConverge<Op>(make: (id: string) => TextCRDT<Op>, seed: number, rounds = 20, replicas = 3): TextCRDT<Op>[] {
  const rng = new Rng(seed);
  const docs = Array.from({ length: replicas }, (_, i) => make(String.fromCharCode(97 + i)));
  for (let r = 0; r < rounds; r++) {
    const outboxes = docs.map((d) => {
      const ops: Op[] = [];
      const k = rng.int(0, 6);
      for (let i = 0; i < k; i++) {
        const op = randomEdit(d, rng);
        if (op) ops.push(op);
      }
      return ops;
    });
    docs.forEach((d, i) => {
      const senders = rng.shuffle(docs.map((_, j) => j).filter((j) => j !== i));
      for (const j of senders) for (const op of outboxes[j]!) d.apply(op);
    });
    const t = docs[0]!.text();
    for (const d of docs) if (d.text() !== t) throw new Error(`round ${r}: "${d.text()}" != "${t}"`);
  }
  return docs;
}

/** Count maximal runs of characters from the same writer in `text`. */
export function runs(text: string, owner: (ch: string) => string): number {
  let n = 0;
  let prev = "";
  for (const ch of text) {
    const o = owner(ch);
    if (o !== prev) n++;
    prev = o;
  }
  return n;
}
