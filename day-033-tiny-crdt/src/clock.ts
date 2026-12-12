// Logical clocks. Replica ids are short strings; they also break ties, so two
// replicas must never share an id.

export type ReplicaId = string;

/** A unique event id: the replica that made it and its counter there. */
export interface Dot {
  readonly replica: ReplicaId;
  readonly counter: number;
}

export function dotKey(d: Dot): string {
  return `${d.replica}:${d.counter}`;
}

export function parseDotKey(key: string): Dot {
  const i = key.lastIndexOf(":");
  if (i <= 0) throw new Error(`bad dot key ${key}`);
  const counter = Number(key.slice(i + 1));
  if (!Number.isInteger(counter) || counter < 1) throw new Error(`bad dot key ${key}`);
  return { replica: key.slice(0, i), counter };
}

export function compareIds(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** A Lamport timestamp with the replica id as tiebreak: a total order. */
export interface Stamp {
  readonly time: number;
  readonly replica: ReplicaId;
}

export function compareStamps(a: Stamp, b: Stamp): number {
  if (a.time !== b.time) return a.time - b.time;
  return compareIds(a.replica, b.replica);
}

export class LamportClock {
  time = 0;
  readonly replica: ReplicaId;
  constructor(replica: ReplicaId) {
    this.replica = replica;
  }

  tick(): Stamp {
    this.time += 1;
    return { time: this.time, replica: this.replica };
  }

  observe(time: number): void {
    if (time > this.time) this.time = time;
  }
}

export type Order = "equal" | "before" | "after" | "concurrent";

/** A vector clock: replica id to the number of its events seen. */
export class VectorClock {
  private readonly entries = new Map<ReplicaId, number>();

  static from(obj: Record<ReplicaId, number>): VectorClock {
    const vc = new VectorClock();
    for (const [r, n] of Object.entries(obj)) vc.set(r, n);
    return vc;
  }

  get(replica: ReplicaId): number {
    return this.entries.get(replica) ?? 0;
  }

  set(replica: ReplicaId, n: number): void {
    if (n <= 0) this.entries.delete(replica);
    else this.entries.set(replica, n);
  }

  /** Count one more event at `replica` and return the new counter. */
  increment(replica: ReplicaId): number {
    const n = this.get(replica) + 1;
    this.entries.set(replica, n);
    return n;
  }

  merge(other: VectorClock): void {
    for (const [r, n] of other.entries) if (n > this.get(r)) this.entries.set(r, n);
  }

  /** True when this clock has seen everything `other` has. */
  dominates(other: VectorClock): boolean {
    for (const [r, n] of other.entries) if (this.get(r) < n) return false;
    return true;
  }

  compare(other: VectorClock): Order {
    const ge = this.dominates(other);
    const le = other.dominates(this);
    if (ge && le) return "equal";
    if (le) return "before";
    if (ge) return "after";
    return "concurrent";
  }

  replicas(): ReplicaId[] {
    return [...this.entries.keys()].sort(compareIds);
  }

  clone(): VectorClock {
    const vc = new VectorClock();
    for (const [r, n] of this.entries) vc.entries.set(r, n);
    return vc;
  }

  toJSON(): Record<ReplicaId, number> {
    const out: Record<ReplicaId, number> = {};
    for (const r of this.replicas()) out[r] = this.entries.get(r)!;
    return out;
  }

  toString(): string {
    return `{${this.replicas().map((r) => `${r}:${this.get(r)}`).join(", ")}}`;
  }
}
