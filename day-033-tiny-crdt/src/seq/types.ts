import type { ReplicaId } from "../clock.ts";

/** An operation-based text CRDT: local edits return ops to broadcast. */
export interface TextCRDT<Op> {
  readonly name: string;
  readonly replica: ReplicaId;
  insertChar(index: number, ch: string): Op;
  deleteChar(index: number): Op;
  /** Applies a remote op; returns false when it was a duplicate. */
  apply(op: Op): boolean;
  text(): string;
  length(): number;
  /** Items stored, tombstones included. */
  storedItems(): number;
}

export function insertText<Op>(doc: TextCRDT<Op>, index: number, text: string): Op[] {
  const ops: Op[] = [];
  let i = index;
  for (const ch of text) ops.push(doc.insertChar(i++, ch));
  return ops;
}

export function deleteText<Op>(doc: TextCRDT<Op>, index: number, count: number): Op[] {
  const ops: Op[] = [];
  for (let k = 0; k < count; k++) ops.push(doc.deleteChar(index));
  return ops;
}

export function checkIndex(index: number, max: number): void {
  if (!Number.isInteger(index) || index < 0 || index > max) {
    throw new RangeError(`index ${index} out of range 0..${max}`);
  }
}
