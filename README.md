# `zj` — Multi-Core SIMD JSON, JSONL, CSV, & TSV Query and Analytics Engine in Pure Go

[![Go Reference](https://pkg.go.dev/badge/github.com/townsendmerino/zj.svg)](https://pkg.go.dev/github.com/townsendmerino/zj)
[![CI](https://github.com/townsendmerino/zj/actions/workflows/ci.yml/badge.svg)](https://github.com/townsendmerino/zj/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`zj` is a zero-dependency, pure-Go (`CGO_ENABLED=0`) multi-core SIMD query, filter, projection, and vectorized analytics engine for **JSON, JSONL, CSV, and TSV**—unifying the jobs of **`jq`**, **`awk` / `cut`**, and lightweight columnar telemetry aggregations (`group_by`, `count`, `sum`, `avg`, `min`, `max`, `p50`–`p99`) in one static binary and importable Go package.

## Table of Contents

- [Introduction](#zj--multi-core-simd-json-jsonl-csv--tsv-query-and-analytics-engine-in-pure-go)
- [Highlights](#highlights)
- [Installation](#installation)
  - [Go Library](#go-library)
  - [CLI (`zj`)](#cli-zj)
- [Algorithms & Architecture](#algorithms--architecture)
- [Go Library Usage](#go-library-usage)
  - [1. Zero-Allocation Path Getters (`Get`, `GetString`, `GetInt`, `GetFloat`)](#1-zero-allocation-path-getters-get-getstring-getint-getfloat)
  - [2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteBytes`, `ExecuteStream`)](#2-compiled-multi-core-query--analytics-pipelines-compile-executebytes-executestream)
- [CLI Reference (`cmd/zj`)](#cli-reference-cmdzj)
- [Benchmarks (Apple M1 Pro, 8 Cores)](#benchmarks-apple-m1-pro-8-cores)
- [Security & Memory Governance](#security--memory-governance)
- [License](#license)

## Highlights

- **Zero external dependencies:** Pure Go standard library only (`CGO_ENABLED=0`), compiling cleanly across macOS, Linux, Windows, BSD, and 32-bit or big-endian architectures.
- **42–72× faster than C `jq` and 24.7× faster than `awk`:** Processes `100 MiB` JSONL telemetry at **1.94–2.42 GiB/s** (`41–51 ms`) and `100 MiB` CSVs (`1.49M` rows) at **1.06 GiB/s** (`94 ms`) across 8 cores, while beating C `jq` by **8.8–17.6×** even on a single core (`-j 1`).
- **14× lower Peak RSS (~100× lower heap) on streaming analytics:** Native lock-free per-shard `group_by` + `count` / `sum` / `avg` / `min` / `max` / unbiased Fisher-Yates reservoir `p50`–`p99` quantiles compute over `100 MiB` JSONL in **51 ms** and **~16 MiB heap** (`116 MiB` total including read-only `mmap` page cache) versus **`3,707 ms` and `1,636 MiB` RSS** for `jq -s`.
- **Zero-allocation Go library (`0.0 allocs/op`):** `zj.Get`, `zj.GetString`, `zj.GetInt`, and `zj.GetFloat` skip non-matching nested subtrees in 64-byte SIMD vectors without allocating DOM maps or `any` interfaces.
- **Go 1.27+ hardware SIMD with exact portable SWAR fallback:** Building with `GOEXPERIMENT=simd` activates ARM64 NEON (`Uint8x16`) or runtime-detected pure-VEX AMD64 AVX2 (`Uint8x32`) 64-byte structural bitmask classifiers, backed by a bit-identical borrow-free 64-bit SWAR fallback.

---

## Installation

### Go Library

```bash
go get github.com/townsendmerino/zj@latest
```

### CLI (`zj`)

**Homebrew (macOS / Linux):**
```bash
brew install --cask townsendmerino/tap/zj
```

**Scoop (Windows):**
```powershell
scoop bucket add townsendmerino https://github.com/townsendmerino/scoop-bucket
scoop install zj
```

**From source (`go install`):**
```bash
# With Go 1.27+ hardware SIMD acceleration (ARM64 NEON / AMD64 AVX2):
GOEXPERIMENT=simd go install github.com/townsendmerino/zj/cmd/zj@latest

# Standard portable build:
go install github.com/townsendmerino/zj/cmd/zj@latest
```

---

## Algorithms & Architecture

1. **64-Byte Vectorized Structural Bitmask Classifier (`internal/simd`):** Classifies quotes, backslashes, newlines, braces/brackets, colons, and field delimiters across 64 bytes per iteration using ARM64 NEON 16-lane weighted `ADDV` movemasks or AMD64 AVX2 `VPMOVMSKB`, resolving cross-block odd-backslash escape carry and cumulative prefix-XOR quote parity in branchless bitwise arithmetic.
2. **O(1) Root-Slot Binding & SIMD Subtree Skipping:** `zj.Compile` binds up to 64 distinct root keys into a flat power-of-2 open-addressed table (`3`-instruction hash lookup). Non-matching nested objects and arrays (`>= 128 B`) are leaped over at `> 10 GiB/s` via 64-byte SIMD brace-depth popcounts (`skipComposite`) without parsing inner tokens.
3. **RFC-4180 Cell-Start CSV / TSV Vector Engine:** Splits multi-megabyte CSV and TSV shards across cores on quote-parity-verified record boundaries, handling embedded newlines and doubled `""` quotes while ignoring stray quotes inside unquoted fields (e.g. `5" nail`).
4. **Lock-Free Multi-Shard Hash Aggregation & Unbiased Reservoir Quantiles:** Each `2 MiB` shard aggregates into thread-local hash buckets (`canonicalGroupKeyBytes`), maintaining exact sorted quantiles up to `65,536` samples per group before switching to Algorithm R reservoir sampling with weighted Fisher-Yates multi-shard merging.

---

## Go Library Usage

### 1. Zero-Allocation Path Getters (`Get`, `GetString`, `GetInt`, `GetFloat`)

```go
package main

import (
	"fmt"

	"github.com/townsendmerino/zj"
)

func main() {
	event := []byte(`{"ts":1735000123,"env":"prod","metrics":{"ms":42.75,"tags":["edge","us-west"]}}`)

	env, _ := zj.GetString(event, "env")                  // "prod" (0 allocs)
	ms, _ := zj.GetFloat(event, "metrics", "ms")          // 42.75  (0 allocs)
	lastTag, _ := zj.GetString(event, "metrics", "tags", "-1") // "us-west"
	fmt.Println(env, ms, lastTag)
}
```

### 2. Compiled Multi-Core Query & Analytics Pipelines (`Compile`, `ExecuteBytes`, `ExecuteStream`)

```go
q, err := zj.Compile(`select(.status >= 500 and .env == "prod") | group_by(.route) | {route: .key, n: count, p99_ms: p99(.ms)} | rsort_by(.p99_ms)`)
if err != nil {
	panic(err)
}

// Stream from any io.Reader (or ExecuteBytes over in-memory slices) with bounded RAM:
err = q.ExecuteStream(os.Stdin, os.Stdout,
	zj.WithWorkers(8),
	zj.WithMaxMemory(256<<20),
)
```

---

## CLI Reference (`cmd/zj`)

```text
Usage: zj [flags] [query] [files...]

Flags:
  -r, --raw-output       Output raw unquoted strings (jq -r)
  -c, --compact-output   Compact single-line JSON output (default true)
  -n, --null-input       Evaluate query once with null input (jq -n)
      --csv              Parse input as RFC-4180 CSV (header row enabled by default)
      --tsv              Parse input as TSV (header row enabled by default)
      --no-header        Treat row 1 of CSV/TSV as data ($1, $2, ...)
      --strict           Fail on malformed JSON records instead of skipping
  -j, --jobs N           Worker goroutines (default GOMAXPROCS)
      --max-memory SIZE  Memory ceiling (e.g. 128M, 1G)
      --stats            Print throughput summary to stderr
  -V, --version          Print version and hardware SIMD status
  -h, --help             Show this help
```

```bash
# Filter & project production 5xx events from a 10 GB JSONL log across all cores:
zj 'select(.status >= 500 and .env == "prod") | {ts, trace_id, ms}' events.jsonl

# Extract TSV columns directly (46x faster than jq -r):
zj -r '[.ts, .route, .status, .ms] | @tsv' events.jsonl

# Compute per-route request count, mean latency, and p99 latency directly over JSONL or CSV:
zj 'group_by(.route) | {route: .key, n: count, avg_ms: avg(.ms), p99_ms: p99(.ms)} | rsort_by(.p99_ms)' events.jsonl
zj --csv 'select(.status >= 500) | group_by(.route) | {route: .key, n: count, sum_ms: sum(.ms)}' access.csv
```

---

## Benchmarks (Apple M1 Pro, 8 Cores)

![zj 4-Panel Pareto Benchmarks vs. C jq, awk, and Go Stdlib](docs/pareto.svg)

All outputs verified byte-for-byte against `jq 1.7.1` and `awk` across `100.0 MiB` JSONL (`387,806` records with nested subtrees) and `100.0 MiB` CSV (`1,494,976` rows).

| Workload (`100.0 MiB` Input) | Tool | Median Time | Throughput | vs. C Incumbent | Peak RSS |
|---|---:|---:|---:|---:|---:|
| **1A. JSONL Filter + Projection**<br>`select(.status >= 500 and .env == "prod") \| {ts, trace_id, ms}` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -c` (`1.7.1`) | **41.3 ms**<br>**201.1 ms**<br>540.0 ms<br>1,760.1 ms | **2,423.7 MiB/s**<br>**497.3 MiB/s**<br>185.2 MiB/s<br>56.8 MiB/s | **42.7×**<br>**8.8×**<br>3.3×<br>1.0× | 106.8 MiB*<br>105.0 MiB*<br>10.9 MiB<br>2.4 MiB |
| **1B. JSONL `@tsv` Extraction**<br>`[.ts, .route, .status, .ms] \| @tsv` (`-r`) | **`zj -r -j 8`**<br>**`zj -r -j 1`**<br>Go `encoding/json`<br>`jq -r` (`1.7.1`) | **51.4 ms**<br>**260.5 ms**<br>614.5 ms<br>2,364.0 ms | **1,946.1 MiB/s**<br>**383.9 MiB/s**<br>162.7 MiB/s<br>42.3 MiB/s | **46.0×**<br>**9.1×**<br>3.8×<br>1.0× | 115.1 MiB*<br>105.3 MiB*<br>10.8 MiB<br>2.5 MiB |
| **1C. JSONL Vectorized Analytics**<br>`group_by(.route)` + `count, avg, p99` | **`zj -j 8`**<br>**`zj -j 1`**<br>Go `encoding/json`<br>`jq -s -c` (`1.7.1`) | **51.4 ms**<br>**211.0 ms**<br>550.5 ms<br>3,707.4 ms | **1,944.1 MiB/s**<br>**474.0 MiB/s**<br>181.6 MiB/s<br>27.0 MiB/s | **72.1×**<br>**17.6×**<br>6.7×<br>1.0× | **116.3 MiB***<br>**114.6 MiB***<br>16.9 MiB<br>**1,635.7 MiB** |
| **2A. CSV Filter + Group-By Sum**<br>`1.49M` rows, `status >= 500` | **`zj --csv -j 8`**<br>**`zj --csv -j 1`**<br>Go `encoding/csv`<br>`awk -F','` | **94.3 ms**<br>**266.0 ms**<br>230.5 ms<br>2,327.5 ms | **1,060.9 MiB/s**<br>**375.9 MiB/s**<br>433.9 MiB/s<br>43.0 MiB/s | **24.7×**<br>**8.7×**<br>10.1×<br>1.0× | 109.3 MiB*<br>108.8 MiB*<br>10.6 MiB<br>1.5 MiB |

*\*On regular files `>= 8 MiB`, macOS `/usr/bin/time -l` includes the `100.0 MiB` clean read-only `mmap` file mapping in Peak RSS (`~6–16 MiB` actual Go heap).*

---

## Security & Memory Governance

See [SECURITY.md](SECURITY.md) for `WithMaxMemory` / `--max-memory` cardinality bounds, stack-bounded zero-allocation composite validation, and `SIGBUS` isolation between `package zj` and `cmd/zj`.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
