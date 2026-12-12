// Causal broadcast. Every message carries its sender's sequence number and
// the vector clock it was sent with. A receiver holds a message back until
// it has delivered everything the sender had seen, then delivers it exactly
// once. Op-based CRDTs need this: an insert after a character, or the delete
// of one, makes no sense before that character exists.

import { type ReplicaId, VectorClock } from "../clock.ts";

export interface Message<P> {
  sender: ReplicaId;
  seq: number;
  deps: Record<ReplicaId, number>;
  payload: P;
}

export interface CausalStats {
  delivered: number;
  duplicates: number;
  maxPending: number;
}

export class CausalReplica<P> {
  readonly id: ReplicaId;
  readonly clock = new VectorClock();
  private readonly log: Message<P>[] = [];
  private pending: Message<P>[] = [];
  private readonly deliver: (payload: P, from: ReplicaId) => void;
  readonly stats: CausalStats = { delivered: 0, duplicates: 0, maxPending: 0 };

  constructor(id: ReplicaId, deliver: (payload: P, from: ReplicaId) => void) {
    this.id = id;
    this.deliver = deliver;
  }

  /** Wraps a local event (already applied by the caller) for sending. */
  broadcast(payload: P): Message<P> {
    const deps = this.clock.toJSON();
    const seq = this.clock.increment(this.id);
    const msg: Message<P> = { sender: this.id, seq, deps, payload };
    this.log.push(msg);
    return msg;
  }

  private ready(m: Message<P>): boolean {
    if (this.clock.get(m.sender) !== m.seq - 1) return false;
    for (const [r, n] of Object.entries(m.deps)) {
      if (r !== m.sender && this.clock.get(r) < n) return false;
    }
    return true;
  }

  receive(m: Message<P>): void {
    if (m.sender === this.id || this.clock.get(m.sender) >= m.seq || this.pending.some((p) => p.sender === m.sender && p.seq === m.seq)) {
      this.stats.duplicates++;
      return;
    }
    this.pending.push(m);
    if (this.pending.length > this.stats.maxPending) this.stats.maxPending = this.pending.length;
    let progress = true;
    while (progress) {
      progress = false;
      for (let i = 0; i < this.pending.length; i++) {
        const p = this.pending[i]!;
        if (this.ready(p)) {
          this.pending.splice(i, 1);
          this.clock.set(p.sender, p.seq);
          this.log.push(p);
          this.stats.delivered++;
          this.deliver(p.payload, p.sender);
          progress = true;
          break;
        }
      }
    }
  }

  pendingCount(): number {
    return this.pending.length;
  }

  /** Messages this replica has delivered that a peer with `clock` lacks. */
  missingFor(clock: VectorClock): Message<P>[] {
    return this.log.filter((m) => clock.get(m.sender) < m.seq);
  }
}
