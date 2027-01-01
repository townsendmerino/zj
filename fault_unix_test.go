//go:build unix && !race

package zj

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

// Finding 6: Real kernel page-fault (SIGBUS / SIGSEGV) recovery under WithFaultSafe(true)
// in ExecuteBytes (stripUTF8BOM / detectFormat) and execRecordSlices worker goroutines (sort_by / reverse).
func TestAudit6_RealMmapTruncateAndWorkerFaultRecovery(t *testing.T) {
	// 1. Concurrent file truncation to 0 bytes right after mmap: stripUTF8BOM / detectFormat fault recovery:
	tmpFile := filepath.Join(t.TempDir(), "truncated.jsonl")
	content := bytes.Repeat([]byte(`{"a":1,"b":"hello"}`+"\n"), 2000)
	if err := os.WriteFile(tmpFile, content, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.OpenFile(tmpFile, os.O_RDWR, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	mapped, err := syscall.Mmap(int(f.Fd()), 0, len(content), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		t.Skipf("mmap unavailable: %v", err)
	}
	defer func() { _ = syscall.Munmap(mapped) }()

	if err := f.Truncate(0); err != nil {
		t.Fatal(err)
	}

	qDot, err := Compile(`.`)
	if err != nil {
		t.Fatal(err)
	}
	err = qDot.ExecuteBytes(mapped, io.Discard, WithFaultSafe(true))
	if err == nil || !strings.Contains(err.Error(), "memory fault") {
		t.Fatalf("ExecuteBytes on truncated mmap returned %v, want memory fault error", err)
	}

	// 2. execRecordSlices spawned worker goroutine fault propagation (stageSortBy / stageReverse):
	pageSz := os.Getpagesize()
	protNone, err := syscall.Mmap(-1, 0, pageSz, syscall.PROT_NONE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		t.Skipf("anon PROT_NONE mmap unavailable: %v", err)
	}
	defer func() { _ = syscall.Munmap(protNone) }()

	recs := make([][]byte, 5000) // > 4096 batchSize -> 2 batches across worker goroutines
	validRec := []byte(`{"k":1}`)
	for i := range recs {
		recs[i] = validRec
	}
	recs[4500] = protNone[:16] // faults inside worker goroutine processing batch 1!

	for _, qStr := range []string{`sort_by(.k)`, `reverse`} {
		q, err := Compile(qStr)
		if err != nil {
			t.Fatal(err)
		}
		cfg := defaultConfig([]Option{WithFaultSafe(true), WithWorkers(4)})
		cfg.ctx = context.Background()
		err = q.execRecordSlices(recs, io.Discard, &cfg)
		if err == nil || !strings.Contains(err.Error(), "memory fault") {
			t.Fatalf("execRecordSlices(%s) on PROT_NONE slice returned %v, want memory fault error", qStr, err)
		}
	}
}
