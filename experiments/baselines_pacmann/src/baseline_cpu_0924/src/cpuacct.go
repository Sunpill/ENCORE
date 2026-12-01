package pianopir

import (
	"sync/atomic"
	"syscall"
	"unsafe"
)

// CPUNanos returns whole-process CPU time in nanoseconds, summed over every thread.
// CLOCK_PROCESS_CPUTIME_ID == 2.
func CPUNanos() int64 {
	var ts syscall.Timespec
	_, _, errno := syscall.Syscall(syscall.SYS_CLOCK_GETTIME, 2, uintptr(unsafe.Pointer(&ts)), 0)
	if errno != 0 {
		panic(errno)
	}
	return int64(ts.Sec)*1000000000 + int64(ts.Nsec)
}

var serverCPUNanos int64
var serverCalls int64

func addServerCPU(delta int64) {
	atomic.AddInt64(&serverCPUNanos, delta)
	atomic.AddInt64(&serverCalls, 1)
}

// ServerCPU returns the accumulated CPU time and call count of the Piano server role,
// i.e. of PianoPIRServer.PrivateQuery, which is the only online work the server does.
func ServerCPU() (int64, int64) {
	return atomic.LoadInt64(&serverCPUNanos), atomic.LoadInt64(&serverCalls)
}
