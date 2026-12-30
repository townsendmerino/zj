# Security Policy & Threat Model

`zj` is designed to safely scan, filter, project, and aggregate **untrusted** JSON, JSONL, CSV, and TSV streams in both Go servers (`package zj`) and CLI pipelines (`cmd/zj`).

---

## Built-In Defenses Against Untrusted Input

### 1. Memory & Cardinality Governance (`WithMaxMemory` / `--max-memory`)
- **Bounded streaming & high-cardinality `group_by` protection:** Every entry point (`ExecuteBytes`, `ExecuteReaderAt`, `ExecuteStream`, `Session`, and `cmd/zj`) enforces `WithMaxMemory` across input records, multi-line JSON carry buffers, CSV headers, `sort_by` collections, and `group_by` hash-table state—returning `zj.ErrLimitExceeded` before high-cardinality keys can exhaust RAM.
- **O(1) bounded quantile estimation:** Exact quantiles (`p50`, `p90`, `p95`, `p99`) cap per-group storage at `65,536` `float64` samples (`512 KiB`) before switching seamlessly to Vitter's Algorithm L geometric-skip reservoir sampling with deterministic chunk-seeded, chunk-ordered multi-shard merging.
- **Zero-allocation RFC-8259 composite validation:** Nested objects and arrays are validated on stack frames up to nesting depth `64` without heap allocation (falling back cleanly to Go's linear-time `json.Valid` and `utf8.Valid` state machines beyond depth `64`), preventing deeply nested or malformed subtrees from amplifying garbage-collector pressure.

### 2. Linear-Time Scanning & Fault-Safe `mmap`
- **`O(N)` malformed input handling:** Unclosed braces, brackets, and stray mid-field CSV quotes (`5" nail`) are bounded to linear `O(N)` scans with RFC-4180 cell-start quote tracking.
- **`SIGBUS` isolation:** `package zj` never calls `mmap`. `cmd/zj` defaults to the constant-RSS `pread` ring (`ExecuteReaderAt`); when `--mmap` is explicitly enabled on files `>= 8 MiB` (within `--max-memory`), `cmd/zj` wraps execution with `debug.SetPanicOnFault(true)` recovery so concurrent file truncation returns a clean error instead of crashing with `SIGBUS`.

---

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities. Report vulnerabilities privately via **[GitHub Private Vulnerability Reporting](https://github.com/townsendmerino/zj/security/advisories/new)** with a minimal reproduction case and commit SHA or tag.
