// A seeded network simulator. Replicas edit a shared text at random while
// the network delays, reorders, drops and duplicates messages and splits
// the replicas into partitions that later heal. Anti-entropy rounds between
// random pairs repair what was lost. Along the way it checks strong eventual
// consistency: any two replicas that have delivered the same set of ops hold
// the same text. At the end everything heals and all replicas must agree.

import { type ReplicaId, VectorClock } from "../clock.ts";
import { type Algo, makeDoc } from "../interleave.ts";
import { Rng } from "../prng.ts";
import { ORSet, PNCounter } from "../state.ts";
import type { TextCRDT } from "../seq/types.ts";
import { CausalReplica, type Message } from "./causal.ts";

export interface SimConfig {
  algo: Algo;
  seed: number;
  replicas: number;
  ticks: number;
  /** Chance per tick that some replica makes an edit. */
  editRate: number;
  drop: number;
  duplicate: number;
  maxDelay: number;
  /** Chance per tick that a partition starts (when none is active). */
  partitionRate: number;
  partitionLength: number;
  antiEntropyEvery: number;
  /** When false, ops go straight to the CRDT in arrival order. */
  causal: boolean;
}

export const DEFAULT_SIM: SimConfig = {
  algo: "Fugue",
  seed: 1,
  replicas: 4,
  ticks: 2000,
  editRate: 0.6,
  drop: 0.1,
  duplicate: 0.05,
  maxDelay: 30,
  partitionRate: 0.003,
  partitionLength: 200,
  antiEntropyEvery: 25,
  causal: true,
};

export interface SimResult {
  config: SimConfig;
  converged: boolean;
  crashed: string | null;
  text: string;
  edits: number;
  sent: number;
  dropped: number;
  duplicated: number;
  resent: number;
  partitions: number;
  maxPending: number;
  secChecks: number;
  secViolations: number;
  healRounds: number;
}

interface InFlight<P> {
  at: number;
  to: number;
  msg: Message<P>;
}

const ALPHA = "abcdefghijklmnopqrstuvwxyz";

export function simulate(partial: Partial<SimConfig> = {}): SimResult {
  const cfg: SimConfig = { ...DEFAULT_SIM, ...partial };
  const rng = new Rng(cfg.seed);
  const ids: ReplicaId[] = Array.from({ length: cfg.replicas }, (_, i) => String.fromCharCode(97 + i));
  const docs: TextCRDT<unknown>[] = ids.map((id) => makeDoc(cfg.algo, id, cfg.seed));
  // In causal mode the broadcast layer orders delivery; in raw mode we
  // still track which messages arrived, but hand them over as they come.
  const nodes = ids.map((id, i) => new CausalReplica<unknown>(id, (op) => docs[i]!.apply(op)));
  const rawSeen = ids.map(() => new Set<string>());
  const rawLog = ids.map(() => [] as Message<unknown>[]);
  const res: SimResult = {
    config: cfg,
    converged: false,
    crashed: null,
    text: "",
    edits: 0,
    sent: 0,
    dropped: 0,
    duplicated: 0,
    resent: 0,
    partitions: 0,
    maxPending: 0,
    secChecks: 0,
    secViolations: 0,
    healRounds: 0,
  };
  let inflight: InFlight<unknown>[] = [];
  let group: number[] | null = null; // partition side per replica
  let partitionEnds = 0;
  let lossy = true;

  const connected = (a: number, b: number) => group === null || group[a] === group[b];

  const send = (from: number, to: number, msg: Message<unknown>, now: number) => {
    res.sent++;
    if (!connected(from, to) || (lossy && rng.chance(cfg.drop))) {
      res.dropped++;
      return;
    }
    inflight.push({ at: now + rng.int(1, cfg.maxDelay), to, msg });
    if (lossy && rng.chance(cfg.duplicate)) {
      res.duplicated++;
      inflight.push({ at: now + rng.int(1, cfg.maxDelay), to, msg });
    }
  };

  const receive = (to: number, msg: Message<unknown>) => {
    if (cfg.causal) {
      nodes[to]!.receive(msg);
      return;
    }
    const k = `${msg.sender}:${msg.seq}`;
    if (!rawSeen[to]!.has(k)) {
      rawSeen[to]!.add(k);
      rawLog[to]!.push(msg);
    }
    docs[to]!.apply(msg.payload);
  };

  const summary = (i: number): VectorClock => {
    if (cfg.causal) return nodes[i]!.clock;
    // A raw replica can only claim a contiguous prefix from each sender.
    const vc = new VectorClock();
    for (const id of ids) {
      let n = 0;
      while (rawSeen[i]!.has(`${id}:${n + 1}`)) n++;
      vc.set(id, n);
    }
    return vc;
  };

  const missing = (from: number, clock: VectorClock): Message<unknown>[] =>
    cfg.causal ? nodes[from]!.missingFor(clock) : rawLog[from]!.filter((m) => clock.get(m.sender) < m.seq);

  const antiEntropy = (a: number, b: number, now: number) => {
    if (!connected(a, b)) return;
    for (const [x, y] of [
      [a, b],
      [b, a],
    ] as const) {
      for (const m of missing(x, summary(y))) {
        res.resent++;
        send(x, y, m, now);
      }
    }
  };

  const edit = (i: number, now: number) => {
    const d = docs[i]!;
    const n = d.length();
    const op = n > 0 && rng.chance(0.25) ? d.deleteChar(rng.int(0, n - 1)) : d.insertChar(rng.int(0, n), rng.pick([...ALPHA]));
    res.edits++;
    const msg = nodes[i]!.broadcast(op);
    if (!cfg.causal) {
      rawSeen[i]!.add(`${msg.sender}:${msg.seq}`);
      rawLog[i]!.push(msg);
    }
    for (let j = 0; j < ids.length; j++) if (j !== i) send(i, j, msg, now);
  };

  const sameOps = (i: number, j: number): boolean => {
    if (cfg.causal) return nodes[i]!.clock.compare(nodes[j]!.clock) === "equal";
    const a = rawSeen[i]!;
    const b = rawSeen[j]!;
    if (a.size !== b.size) return false;
    for (const k of a) if (!b.has(k)) return false;
    return true;
  };

  const secCheck = () => {
    for (let i = 0; i < ids.length; i++) {
      for (let j = i + 1; j < ids.length; j++) {
        if (sameOps(i, j)) {
          res.secChecks++;
          if (docs[i]!.text() !== docs[j]!.text()) res.secViolations++;
        }
      }
    }
  };

  const deliverDue = (now: number) => {
    const due = inflight.filter((f) => f.at <= now);
    inflight = inflight.filter((f) => f.at > now);
    rng.shuffle(due);
    for (const f of due) receive(f.to, f.msg);
  };

  try {
    let now = 0;
    for (; now < cfg.ticks; now++) {
      if (group === null && rng.chance(cfg.partitionRate)) {
        group = ids.map(() => rng.int(0, 1));
        partitionEnds = now + cfg.partitionLength;
        res.partitions++;
      } else if (group !== null && now >= partitionEnds) {
        group = null;
      }
      if (rng.chance(cfg.editRate)) edit(rng.int(0, ids.length - 1), now);
      deliverDue(now);
      if (now % cfg.antiEntropyEvery === 0) {
        const a = rng.int(0, ids.length - 1);
        const b = (a + rng.int(1, ids.length - 1)) % ids.length;
        antiEntropy(a, b, now);
      }
      if (now % 10 === 0) secCheck();
    }
    // Heal: no partitions, no loss, full anti-entropy until quiet.
    group = null;
    lossy = false;
    for (let round = 0; round < 50; round++) {
      res.healRounds = round + 1;
      while (inflight.length) deliverDue((now += cfg.maxDelay));
      for (let a = 0; a < ids.length; a++) for (let b = a + 1; b < ids.length; b++) antiEntropy(a, b, now);
      if (inflight.length === 0) break;
    }
    secCheck();
  } catch (e) {
    res.crashed = (e as Error).message;
  }
  for (const n of nodes) res.maxPending = Math.max(res.maxPending, n.stats.maxPending);
  const texts = docs.map((d) => d.text());
  res.text = texts[0]!;
  res.converged = res.crashed === null && texts.every((t) => t === texts[0]);
  return res;
}

export interface StateSimResult {
  converged: boolean;
  counter: number;
  expectedCounter: number;
  set: string[];
  merges: number;
}

/**
 * The same kind of hostile network for state-based CRDTs: replicas gossip
 * whole states (a PN counter and an OR-Set), and states may be lost,
 * duplicated or arrive late and out of order. Nothing is buffered.
 */
export function simulateState(seed: number, replicas = 4, ticks = 2000, drop = 0.3): StateSimResult {
  const rng = new Rng(seed);
  const ids = Array.from({ length: replicas }, (_, i) => String.fromCharCode(97 + i));
  const counters = ids.map(() => new PNCounter());
  const sets = ids.map(() => new ORSet());
  let inflight: { at: number; to: number; c: PNCounter; s: ORSet }[] = [];
  let expected = 0;
  let merges = 0;
  const gossip = (i: number, now: number, lossy: boolean) => {
    const to = (i + rng.int(1, replicas - 1)) % replicas;
    if (lossy && rng.chance(drop)) return;
    inflight.push({ at: now + rng.int(1, 40), to, c: counters[i]!.clone(), s: sets[i]!.clone() });
  };
  let now = 0;
  for (; now < ticks; now++) {
    const i = rng.int(0, replicas - 1);
    const r = rng.next();
    if (r < 0.3) {
      const d = rng.int(1, 5);
      counters[i]!.increment(ids[i]!, d);
      expected += d;
    } else if (r < 0.45) {
      counters[i]!.decrement(ids[i]!, 2);
      expected -= 2;
    } else if (r < 0.7) sets[i]!.add(ids[i]!, `item${rng.int(0, 9)}`);
    else if (r < 0.85) sets[i]!.remove(`item${rng.int(0, 9)}`);
    else gossip(i, now, true);
    const due = inflight.filter((f) => f.at <= now);
    inflight = inflight.filter((f) => f.at > now);
    for (const f of rng.shuffle(due)) {
      counters[f.to]!.merge(f.c);
      sets[f.to]!.merge(f.s);
      merges++;
    }
  }
  // Heal: a ring of lossless merges, twice around.
  for (let k = 0; k < 2 * replicas; k++) {
    const a = k % replicas;
    const b = (a + 1) % replicas;
    counters[b]!.merge(counters[a]!);
    sets[b]!.merge(sets[a]!);
    merges++;
  }
  const v = counters[0]!.value();
  const s = sets[0]!.values();
  const converged =
    counters.every((c) => c.value() === v) && sets.every((x) => JSON.stringify(x.values()) === JSON.stringify(s));
  return { converged, counter: v, expectedCounter: expected, set: s, merges };
}
