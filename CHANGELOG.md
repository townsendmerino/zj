# Changelog

## [v0.1.0] - 2026-12-29

### Features
- **Zero-dependency multi-core SIMD JSON / JSONL / CSV / TSV engine (`package zj` & `cmd/zj`):** 64-byte ARM64 NEON, pure-VEX AMD64 AVX2, and borrow-free 64-bit SWAR structural bitmask classifier (`GOEXPERIMENT=simd`, `CGO_ENABLED=0`), achieving **42–72×** speedups over C `jq-1.7.1` and **24.7×** over `awk`.
- **Zero-allocation Go library getters:** `zj.Get`, `zj.GetString`, `zj.GetInt`, and `zj.GetFloat` (`0.0 allocs/op`) with 64-byte SIMD `skipComposite` subtree skipping and UTF-16 surrogate pair unescaping.
- **Vectorized lock-free analytics:** Native `count`, `sum`, `avg`, `min`, `max`, `p50`, `p90`, `p95`, `p99`, `group_by`, `sort_by`, `rsort_by`, `reverse`, `limit`, `@tsv`, and `@csv` over raw JSONL, pretty JSON, top-level JSON arrays, CSV, and TSV (`14×` lower Peak RSS than `jq -s`).
- **Defense-in-depth hardening:** `WithMaxMemory` enforcement across records and high-cardinality `group_by` state, RFC-4180 cell-start CSV quote state machine, fault-safe `>= 8 MiB` read-only `mmap` in `cmd/zj`, and interruptible `stdin`.
