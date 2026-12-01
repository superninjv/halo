# SPDX-License-Identifier: FSL-1.1-ALv2
ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
GPU_ARCH ?= gfx1200
# -rdynamic puts the kernels' host-side names in the dynamic symbol table, which is how
# --node-profile names the kernel behind each graph node.
#
# KERNEL_SCHEDULER is the order LLVM's AMDGPU backend puts a kernel's instructions in. Its default
# keeps register use low, and in the batched trellis loop with three or more tokens on a tile that
# made it issue each table lookup and wait for it before issuing the next; the lookups are what
# that kernel's time follows. max-memory-clause issues a chunk's lookups together. It reorders
# instructions and changes no arithmetic. Measured on the RX 9060 XT, 2026-11-29, v945-bw-kkt,
# drafter K=2 with shared tiles: default 79.68 tok/s, max-ilp 83.18, max-memory-clause 84.64;
# plain decode 59.92, 59.88, 60.01.
KERNEL_SCHEDULER ?= max-memory-clause
HIPFLAGS ?= -O3 -std=c++17 --offload-arch=$(GPU_ARCH) -I$(ROCM_PATH)/include -L$(ROCM_PATH)/lib -fno-math-errno -pthread -rdynamic -mllvm -amdgpu-sched-strategy=$(KERNEL_SCHEDULER)

all: inkling_hip test_kernels_hip

inkling_hip: engine_hip.hip safetensors.hpp trellis_hip.cuh dense_hip.cuh kv_cache_hip.cuh mtp_hip.cuh
	$(HIPCC) $(HIPFLAGS) -o $@.partial engine_hip.hip && mv -f $@.partial $@

test_kernels_hip: test_kernels_hip.hip safetensors.hpp trellis_hip.cuh dense_hip.cuh kv_cache_hip.cuh
	$(HIPCC) $(HIPFLAGS) -o $@.partial test_kernels_hip.hip && mv -f $@.partial $@

clean:
	rm -f inkling_hip test_kernels_hip *.partial

.PHONY: all clean
