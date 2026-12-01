# SPDX-License-Identifier: FSL-1.1-ALv2
# Jack's serving build, kept out of the project's Makefile:
#     make -C runtime_hip -f serve.mk
# It takes the compiler and its flags from the Makefile and adds one binary, inkling_serve: the
# project's engine source, included unedited by serve_hip.hip, with the session layer on top.
include Makefile

# SERVE_BINARY=<name> builds it under another name, for trying a change while the service keeps
# running the binary it has.
SERVE_BINARY ?= inkling_serve
.DEFAULT_GOAL := $(SERVE_BINARY)

$(SERVE_BINARY): serve_hip.hip session_hip.cuh stream_seam_hip.cuh stream_kernels_hip.cuh engine_hip.hip safetensors.hpp trellis_hip.cuh dense_hip.cuh kv_cache_hip.cuh mtp_hip.cuh
	$(HIPCC) $(HIPFLAGS) -o $@.partial serve_hip.hip && mv -f $@.partial $@
