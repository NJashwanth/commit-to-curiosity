# PostgreSQL isolation specs

These `.spec` files and their expected outputs in `expected/` are copied
unchanged from PostgreSQL's isolation test suite
(`src/test/isolation/specs` and `src/test/isolation/expected`) at commit
`8a892d6cbd1e84048456bc8f0f92b67de21dea7d`. They are covered by the
PostgreSQL License, reproduced in `COPYRIGHT-PostgreSQL`.

`tiny-mvcc pg-isolation specs/` runs every permutation of every spec on
tiny-mvcc and compares its output with the expected file byte for byte.

Ported: the 13 specs below, which use only plain tables, primary keys and
the SQL that tiny-mvcc's small SQL layer understands.

| spec | what it checks |
|------|----------------|
| simple-write-skew | two updates that each read the other's row |
| classroom-scheduling | double booking a room through overlapping time ranges (phantom) |
| two-ids | a three-transaction cycle through two tables and a read-only reader |
| receipt-report | Fekete's batch-processing read-only anomaly, 210 permutations |
| temporal-range-integrity | deleting a statute while an offense citing it is inserted |
| referential-integrity | a foreign key enforced by hand with SELECTs |
| total-cash | two withdrawals that each check the total balance |
| project-manager | a manager demoted while a project is assigned to them |
| read-only-anomaly | the read-only anomaly under REPEATABLE READ (allowed) |
| read-only-anomaly-2 | the same under SERIALIZABLE (prevented) |
| read-only-anomaly-3 | the same with READ ONLY DEFERRABLE, which waits for a safe snapshot |
| predicate-lock-hot-tuple | predicate locks on a row updated in place (HOT) |
| update-conflict-out | conflict out to a transaction through a newer, aborted version |

Not ported:

- `ri-trigger` needs PL/pgSQL trigger functions.
- `read-write-unique`, `read-write-unique-2` and `-4` need a second insert of
  the same key to block on the first (row-level lock waits), and `-4` also
  needs `COALESCE` and `MAX`; tiny-mvcc never blocks writers.
- `read-write-unique-3` needs SQL functions and `NOT EXISTS`.
- `multiple-row-versions` loads a million rows with `generate_series` and
  `ALTER TABLE`.
- `prepared-transactions` needs two-phase commit.
- `predicate-gin`, `predicate-gist`, `predicate-hash`, `index-only-scan`,
  `partial-index` and the `serializable-parallel` specs test PostgreSQL's
  other index types, index-only scans and parallel query.
