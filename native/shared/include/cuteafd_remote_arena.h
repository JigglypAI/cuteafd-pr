#pragma once

#include <stddef.h>
#include <stdint.h>
#include "cuteafd_status.h"

#ifdef __cplusplus
extern "C" {
#endif

/* RemoteArena one-sided RC RDMA verbs ABI (RFC #425 R2, Appendix A).
 * Kept strictly separate from CuteafdRdmaRcEndpointHandle so arena QP sets
 * can be created, drained, and torn down without touching MoE/exchange QPs. */

enum {
  CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR = 0,
  CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER = 1,
};

enum {
  CUTEAFD_REMOTE_ARENA_OP_UNKNOWN = 0,
  CUTEAFD_REMOTE_ARENA_OP_READ = 1,
  CUTEAFD_REMOTE_ARENA_OP_WRITE = 2,
};

enum {
  CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE = 1u << 0,
  CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ = 1u << 1,
  CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE = 1u << 2,
};

enum {
  CUTEAFD_REMOTE_ARENA_MTU_256 = 1,
  CUTEAFD_REMOTE_ARENA_MTU_512 = 2,
  CUTEAFD_REMOTE_ARENA_MTU_1024 = 3,
  CUTEAFD_REMOTE_ARENA_MTU_2048 = 4,
  CUTEAFD_REMOTE_ARENA_MTU_4096 = 5,
};

enum {
  CUTEAFD_REMOTE_ARENA_MAX_CHAIN = 16,
  CUTEAFD_REMOTE_ARENA_MAX_POLL = 32,
  CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET = 16,
  CUTEAFD_REMOTE_ARENA_WC_SUCCESS = 0,
  CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR = 5,
};

typedef struct cuteafd_remote_arena_caps_t {
  uint32_t max_qp_rd_atom;
  uint32_t max_qp_init_rd_atom;
  uint32_t max_qp_wr;
  uint32_t max_cqe;
  uint32_t active_mtu;
  uint32_t max_msg_sz;
  uint64_t max_mr_size;
} cuteafd_remote_arena_caps_t;

typedef struct cuteafd_remote_arena_qp_t {
  uint32_t qpn;
  uint32_t psn;
  uint32_t mtu;
  uint32_t cap;
  uint8_t gid[16];
  uint16_t lid;
  uint16_t reserved;
} cuteafd_remote_arena_qp_t;

typedef struct cuteafd_remote_arena_op_t {
  uint32_t local_region;
  uint32_t rkey;
  uint32_t bytes;
  uint64_t local_offset;
  uint64_t remote_offset;
  uint64_t wr_id;
} cuteafd_remote_arena_op_t;

typedef struct cuteafd_remote_arena_wc_t {
  uint64_t wr_id;
  uint32_t status;
  uint32_t opcode; /* valid only when status == CUTEAFD_REMOTE_ARENA_WC_SUCCESS */
  uint32_t qp_num;
  uint32_t vendor_err;
} cuteafd_remote_arena_wc_t;

cuteafd_status_t cuteafd_remote_arena_open(
    const char* dev, uint32_t port, uint32_t gid_index,
    cuteafd_remote_arena_caps_t* out_caps, void** out_ctx);

cuteafd_status_t cuteafd_remote_arena_register_host(
    void* ctx, void* ptr, size_t bytes, uint32_t access, int iova_zero,
    uint32_t* region, uint32_t* lkey, uint32_t* rkey);

cuteafd_status_t cuteafd_remote_arena_register_device(
    void* ctx, void* dev_ptr, size_t bytes, int relaxed_read_source,
    uint32_t* region, uint32_t* lkey);

cuteafd_status_t cuteafd_remote_arena_deregister(void* ctx, uint32_t region);

cuteafd_status_t cuteafd_remote_arena_create_set(
    void* ctx, uint32_t role, uint32_t qps, uint32_t window,
    void** out_set, cuteafd_remote_arena_qp_t* out_qps);

/* Negotiates path MTU = min(local, peer) and max_rd_atomic = depth, verified via ibv_query_qp. */
cuteafd_status_t cuteafd_remote_arena_connect(
    void* set, uint32_t qp, const cuteafd_remote_arena_qp_t* peer, uint32_t depth);

/* Single-opcode batched post (n <= 16). Sets *posted to the exact prefix that entered the SQ. */
cuteafd_status_t cuteafd_remote_arena_post(
    void* set, uint32_t qp, uint32_t opcode,
    const cuteafd_remote_arena_op_t* ops, uint32_t n, uint32_t* posted);

/* Polls up to min(max, 32) CQEs. opcode is populated only when status == SUCCESS. */
cuteafd_status_t cuteafd_remote_arena_poll(
    void* set, cuteafd_remote_arena_wc_t* out, uint32_t max, uint32_t* n);

/* ib_drain_sq pattern: transition QP to ERR and post a signaled 0-byte marker. */
cuteafd_status_t cuteafd_remote_arena_drain_qp(
    void* set, uint32_t qp, uint64_t marker_wr_id);

/* Tears down only this QP set; retains all MRs on ctx (including on failure). */
cuteafd_status_t cuteafd_remote_arena_destroy_set(void* set);

/* Closes context after all QP sets are destroyed; deregisters any remaining MRs. */
cuteafd_status_t cuteafd_remote_arena_close(void* ctx);

/* RFC B2 helper: computes the host-page-aligned interior slice of an over-allocated
 * dma-buf exportable allocation without exporting padding outside [raw_ptr, raw_ptr+raw_bytes). */
cuteafd_status_t cuteafd_remote_arena_dmabuf_interior(
    uintptr_t raw_ptr, size_t raw_bytes, size_t logical_bytes, size_t page_bytes,
    uintptr_t* out_ptr, size_t* out_bytes);

#ifdef __cplusplus
}
#endif
