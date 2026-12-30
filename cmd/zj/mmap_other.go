//go:build !unix

package main

import "os"

const mmapThreshold = 8 << 20 // 8 MiB

func isBrokenPipe(_ error) bool {
	return false
}

func tryMmapFile(_ *os.File, _ int64) ([]byte, func(), bool) {
	return nil, nil, false
}
