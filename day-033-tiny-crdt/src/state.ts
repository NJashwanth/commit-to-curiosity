// State-based CRDTs (CvRDTs). Each one is a join semilattice: merge is
// commutative, associative and idempotent, so replicas that have merged the
// same states hold the same value no matter the order, the grouping or how
// many times a state arrived.

import {
  type ReplicaId,
  type Stamp,
  VectorClock,
  compareIds,
  compareStamps,
  dotKey,
  parseDotKey,
} from "./clock.ts";

export interface StateCRDT<Self> {
  merge(other: Self): void;
  clone(): Self;
  /** A canonical plain form: equal states give equal JSON. */
  toJSON(): unknown;
}

export function sameState<T extends StateCRDT<T>>(a: T, b: T): boolean {
  return JSON.stringify(a.toJSON()) === JSON.stringify(b.toJSON());
}

function sortedRecord(m: Map<string, number>): Record<string, number> {
  const out: Record<string, number> = {};
  for (const k of [...m.keys()].sort(compareIds)) out[k] = m.get(k)!;
  return out;
}

/** Grow-only counter: one slot per replica, merged by max. */
export class GCounter implements StateCRDT<GCounter> {
  private readonly slots = new Map<ReplicaId, number>();

  increment(replica: ReplicaId, by = 1): void {
    if (!Number.isInteger(by) || by < 0) throw new Error("a GCounter only grows by whole numbers");
    if (by === 0) return;
    this.slots.set(replica, (this.slots.get(replica) ?? 0) + by);
  }

  value(): number {
    let sum = 0;
    for (const n of this.slots.values()) sum += n;
    return sum;
  }

  merge(other: GCounter): void {
    for (const [r, n] of other.slots) if (n > (this.slots.get(r) ?? 0)) this.slots.set(r, n);
  }

  clone(): GCounter {
    const c = new GCounter();
    for (const [r, n] of this.slots) c.slots.set(r, n);
    return c;
  }

  toJSON(): Record<string, number> {
    return sortedRecord(this.slots);
  }
}

/** Counter that can go down: increments and decrements in two GCounters. */
export class PNCounter implements StateCRDT<PNCounter> {
  private p = new GCounter();
  private n = new GCounter();

  increment(replica: ReplicaId, by = 1): void {
    this.p.increment(replica, by);
  }

  decrement(replica: ReplicaId, by = 1): void {
    this.n.increment(replica, by);
  }

  value(): number {
    return this.p.value() - this.n.value();
  }

  merge(other: PNCounter): void {
    this.p.merge(other.p);
    this.n.merge(other.n);
  }

  clone(): PNCounter {
    const c = new PNCounter();
    c.p = this.p.clone();
    c.n = this.n.clone();
    return c;
  }

  toJSON(): unknown {
    return { p: this.p.toJSON(), n: this.n.toJSON() };
  }
}

/** Last-writer-wins register: the write with the greatest stamp wins. */
export class LWWRegister<V> implements StateCRDT<LWWRegister<V>> {
  private val: V | undefined;
  private stamp: Stamp | undefined;

  set(value: V, stamp: Stamp): void {
    if (this.stamp === undefined || compareStamps(stamp, this.stamp) > 0) {
      this.val = value;
      this.stamp = stamp;
    }
  }

  value(): V | undefined {
    return this.val;
  }

  timestamp(): Stamp | undefined {
    return this.stamp;
  }

  merge(other: LWWRegister<V>): void {
    if (other.stamp !== undefined) this.set(other.val as V, other.stamp);
  }

  clone(): LWWRegister<V> {
    const c = new LWWRegister<V>();
    c.val = this.val;
    c.stamp = this.stamp;
    return c;
  }

  toJSON(): unknown {
    return this.stamp === undefined ? null : { value: this.val, stamp: this.stamp };
  }
}

interface Versioned<V> {
  value: V;
  clock: VectorClock;
}

/**
 * Multi-value register: a write replaces every value it has seen, and writes
 * that were concurrent are all kept, so the reader sees the conflict.
 */
export class MVRegister<V> implements StateCRDT<MVRegister<V>> {
  private entries: Versioned<V>[] = [];

  set(replica: ReplicaId, value: V): void {
    const clock = new VectorClock();
    for (const e of this.entries) clock.merge(e.clock);
    clock.increment(replica);
    this.entries = [{ value, clock }];
  }

  /** Concurrent values, in a canonical order. */
  values(): V[] {
    return this.sorted().map((e) => e.value);
  }

  merge(other: MVRegister<V>): void {
    const all = [...this.entries, ...other.entries];
    const kept: Versioned<V>[] = [];
    for (const e of all) {
      const dominated = all.some((o) => o.clock.compare(e.clock) === "after");
      const dup = kept.some((k) => k.clock.compare(e.clock) === "equal");
      if (!dominated && !dup) kept.push(e);
    }
    this.entries = kept;
  }

  clone(): MVRegister<V> {
    const c = new MVRegister<V>();
    c.entries = this.entries.map((e) => ({ value: e.value, clock: e.clock.clone() }));
    return c;
  }

  private sorted(): Versioned<V>[] {
    return [...this.entries].sort((a, b) => compareIds(a.clock.toString(), b.clock.toString()));
  }

  toJSON(): unknown {
    return this.sorted().map((e) => ({ value: e.value, clock: e.clock.toJSON() }));
  }
}

/**
 * Add-wins observed-remove set with dots and a causal context, as in the
 * optimized OR-Set. Each add gets a fresh dot; a remove deletes the dots it
 * has seen, and the context remembers them so they never come back. An add
 * concurrent with a remove has a dot the remover never saw, so it survives.
 *
 * With whole-state merges every replica's context stays contiguous per
 * replica, so a version vector is enough to hold it.
 */
export class ORSet implements StateCRDT<ORSet> {
  private readonly dots = new Map<string, Set<string>>();
  private readonly context = new VectorClock();

  add(replica: ReplicaId, element: string): void {
    const counter = this.context.increment(replica);
    this.dots.set(element, new Set([dotKey({ replica, counter })]));
  }

  remove(element: string): void {
    this.dots.delete(element);
  }

  has(element: string): boolean {
    return this.dots.has(element);
  }

  values(): string[] {
    return [...this.dots.keys()].sort(compareIds);
  }

  private seen(key: string): boolean {
    const d = parseDotKey(key);
    return this.context.get(d.replica) >= d.counter;
  }

  merge(other: ORSet): void {
    const elements = new Set([...this.dots.keys(), ...other.dots.keys()]);
    for (const e of elements) {
      const mine = this.dots.get(e) ?? new Set<string>();
      const theirs = other.dots.get(e) ?? new Set<string>();
      const kept = new Set<string>();
      for (const d of mine) if (theirs.has(d) || !other.seen(d)) kept.add(d);
      for (const d of theirs) if (mine.has(d) || !this.seen(d)) kept.add(d);
      if (kept.size > 0) this.dots.set(e, kept);
      else this.dots.delete(e);
    }
    this.context.merge(other.context);
  }

  clone(): ORSet {
    const c = new ORSet();
    for (const [e, ds] of this.dots) c.dots.set(e, new Set(ds));
    c.context.merge(this.context);
    return c;
  }

  toJSON(): unknown {
    const dots: Record<string, string[]> = {};
    for (const e of this.values()) dots[e] = [...this.dots.get(e)!].sort(compareIds);
    return { dots, context: this.context.toJSON() };
  }
}

const TOMBSTONE = Symbol("deleted");
type Slot<V> = V | typeof TOMBSTONE;

/** A map of last-writer-wins registers; deletes are writes of a tombstone. */
export class LWWMap<V> implements StateCRDT<LWWMap<V>> {
  private readonly regs = new Map<string, LWWRegister<Slot<V>>>();

  private reg(key: string): LWWRegister<Slot<V>> {
    let r = this.regs.get(key);
    if (!r) {
      r = new LWWRegister<Slot<V>>();
      this.regs.set(key, r);
    }
    return r;
  }

  set(key: string, value: V, stamp: Stamp): void {
    this.reg(key).set(value, stamp);
  }

  delete(key: string, stamp: Stamp): void {
    this.reg(key).set(TOMBSTONE, stamp);
  }

  get(key: string): V | undefined {
    const v = this.regs.get(key)?.value();
    return v === TOMBSTONE ? undefined : v;
  }

  entries(): [string, V][] {
    const out: [string, V][] = [];
    for (const k of [...this.regs.keys()].sort(compareIds)) {
      const v = this.regs.get(k)!.value();
      if (v !== TOMBSTONE) out.push([k, v as V]);
    }
    return out;
  }

  merge(other: LWWMap<V>): void {
    for (const [k, r] of other.regs) this.reg(k).merge(r);
  }

  clone(): LWWMap<V> {
    const c = new LWWMap<V>();
    for (const [k, r] of this.regs) c.regs.set(k, r.clone());
    return c;
  }

  toJSON(): unknown {
    const out: Record<string, unknown> = {};
    for (const k of [...this.regs.keys()].sort(compareIds)) {
      const r = this.regs.get(k)!;
      const v = r.value();
      out[k] = { value: v === TOMBSTONE ? "<deleted>" : v, stamp: r.timestamp() };
    }
    return out;
  }
}
