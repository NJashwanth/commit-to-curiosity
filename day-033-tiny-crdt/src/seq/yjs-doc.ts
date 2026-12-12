// Yjs (YATA) behind the same interface, as an independent reference: real
// Y.Doc instances whose per-edit updates are the ops.

import * as Y from "yjs";
import type { ReplicaId } from "../clock.ts";
import { type TextCRDT, checkIndex } from "./types.ts";

export class YjsText implements TextCRDT<Uint8Array> {
  readonly name = "Yjs";
  readonly replica: ReplicaId;
  readonly doc: Y.Doc;
  private readonly ytext: Y.Text;
  private last: Uint8Array | null = null;

  /** `clientId` is Yjs's numeric replica id; it also breaks ties. */
  constructor(replica: ReplicaId, clientId: number) {
    this.replica = replica;
    this.doc = new Y.Doc();
    this.doc.clientID = clientId;
    this.ytext = this.doc.getText("t");
    this.doc.on("update", (u: Uint8Array, origin: unknown) => {
      if (origin !== "remote") this.last = u;
    });
  }

  private take(): Uint8Array {
    const u = this.last!;
    this.last = null;
    return u;
  }

  insertChar(index: number, ch: string): Uint8Array {
    checkIndex(index, this.ytext.length);
    this.ytext.insert(index, ch);
    return this.take();
  }

  deleteChar(index: number): Uint8Array {
    checkIndex(index, this.ytext.length - 1);
    this.ytext.delete(index, 1);
    return this.take();
  }

  apply(op: Uint8Array): boolean {
    const before = Y.encodeStateVector(this.doc);
    const delsBefore = Y.encodeStateAsUpdate(this.doc).length;
    Y.applyUpdate(this.doc, op, "remote");
    const after = Y.encodeStateVector(this.doc);
    if (before.length !== after.length || before.some((b, i) => b !== after[i])) return true;
    return Y.encodeStateAsUpdate(this.doc).length !== delsBefore;
  }

  text(): string {
    return this.ytext.toString();
  }

  length(): number {
    return this.ytext.length;
  }

  storedItems(): number {
    let n = 0;
    let item = this.ytext._start;
    while (item) {
      n += item.length;
      item = item.right;
    }
    return n;
  }

  check(): void {}
}
