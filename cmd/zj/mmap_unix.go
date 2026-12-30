//go:build unix

package main

import (
	"errors"
	"os"
	"syscall"
)

const mmapThreshold = 8 << 20 // 8 MiB

func isBrokenPipe(err error) bool {
	return errors.Is(err, syscall.EPIPE)
}

func tryMmapFile(f *os.File, size int64) ([]byte, func(), bool) {
	if size < mmapThreshold || size > int64(int(^uint(0)>>1)) {
		return nil, nil, false
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, nil, false
	}
	return data, func() { _ = syscall.Munmap(data) }, true
}
