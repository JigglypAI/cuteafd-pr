#pragma once

#include "cuteafd_remote_arena.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuteafd {

inline constexpr uint32_t kRemoteArenaAllHostAccess =
    CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE |
    CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ |
    CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE;

inline bool remote_arena_valid_mtu(uint32_t mtu) {
  return mtu >= CUTEAFD_REMOTE_ARENA_MTU_256 && mtu <= CUTEAFD_REMOTE_ARENA_MTU_4096;
}

inline uint32_t remote_arena_path_mtu(uint32_t local_mtu, uint32_t peer_mtu) {
  return std::min(local_mtu, peer_mtu);
}

inline bool remote_arena_valid_role(uint32_t role) {
  return role == CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR ||
         role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER;
}

inline bool remote_arena_valid_opcode(uint32_t opcode) {
  return opcode == CUTEAFD_REMOTE_ARENA_OP_READ ||
         opcode == CUTEAFD_REMOTE_ARENA_OP_WRITE;
}

// RFC B3: Linux ib_uverbs_reg_mr rejects REMOTE_WRITE without LOCAL_WRITE with EINVAL.
// REMOTE_READ alone (for Engram serving MRs) is valid.
inline bool remote_arena_valid_host_access(uint32_t access) {
  if (access == 0 || (access & ~kRemoteArenaAllHostAccess) != 0) {
    return false;
  }
  if ((access & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE) != 0 &&
      (access & CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE) == 0) {
    return false;
  }
  return true;
}

inline bool remote_arena_valid_depth(
    uint32_t role, uint32_t local_cap, uint32_t peer_cap, uint32_t depth, uint32_t window) {
  if (!remote_arena_valid_role(role) || local_cap == 0 || peer_cap == 0) {
    return false;
  }
  const uint32_t max_allowed = std::min(local_cap, peer_cap);
  if (depth == 0 || depth > max_allowed || depth > 255u) {
    return false;
  }
  if (role == CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR && depth > window) {
    return false;
  }
  return true;
}

// Computes exact prefix count that entered the hardware SQ when ibv_post_send returns bad_wr.
template <typename Wr>
inline uint32_t remote_arena_partial_post_count(const Wr* base, uint32_t n, const Wr* bad_wr) {
  if (base == nullptr || bad_wr == nullptr || n == 0) {
    return 0;
  }
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
  const uintptr_t bad_addr = reinterpret_cast<uintptr_t>(bad_wr);
  const uintptr_t span_bytes = static_cast<uintptr_t>(n) * sizeof(Wr);
  if (bad_addr < base_addr || bad_addr - base_addr >= span_bytes) {
    return 0;
  }
  const uintptr_t delta = bad_addr - base_addr;
  if (delta % sizeof(Wr) != 0) {
    return 0;
  }
  return static_cast<uint32_t>(delta / sizeof(Wr));
}

// RFC B2: host-page-aligned interior slice of an over-allocated dma-buf allocation.
inline bool remote_arena_compute_dmabuf_interior(
    uintptr_t raw_ptr, size_t raw_bytes, size_t logical_bytes, size_t page_bytes,
    uintptr_t* out_ptr, size_t* out_bytes) {
  if (raw_ptr == 0 || raw_bytes == 0 || logical_bytes == 0 || out_ptr == nullptr ||
      out_bytes == nullptr) {
    return false;
  }
  if (page_bytes < 4096 || (page_bytes & (page_bytes - 1)) != 0) {
    return false;
  }
  if (raw_ptr > std::numeric_limits<uintptr_t>::max() - (page_bytes - 1)) {
    return false;
  }
  const uintptr_t aligned_ptr = (raw_ptr + (page_bytes - 1)) & ~(static_cast<uintptr_t>(page_bytes) - 1);
  if (logical_bytes > std::numeric_limits<size_t>::max() - (page_bytes - 1)) {
    return false;
  }
  const size_t aligned_len = (logical_bytes + (page_bytes - 1)) & ~(page_bytes - 1);
  if (aligned_len == 0) {
    return false;
  }
  const size_t offset = static_cast<size_t>(aligned_ptr - raw_ptr);
  if (offset > raw_bytes || aligned_len > raw_bytes - offset) {
    return false;
  }
  if (aligned_ptr > std::numeric_limits<uintptr_t>::max() - aligned_len) {
    return false;
  }
  *out_ptr = aligned_ptr;
  *out_bytes = aligned_len;
  return true;
}

// Resolves `ah_attr.dlid` for RTR (mirrors `modify_rc_qp_to_rtr` in `cuteafd_native.cc`).
// On RoCEv2 (Ethernet), LIDs are unused (0); on native InfiniBand, uses `peer_lid`
// (or `local_lid` for loopback when `peer_lid == 0`) and rejects 0.
inline bool remote_arena_resolve_dlid(
    bool is_ethernet, uint16_t peer_lid, uint16_t local_lid, uint16_t* out_dlid) {
  if (out_dlid == nullptr) {
    return false;
  }
  const uint16_t dlid = peer_lid != 0 ? peer_lid : local_lid;
  if (!is_ethernet && dlid == 0) {
    *out_dlid = 0;
    return false;
  }
  *out_dlid = is_ethernet ? 0u : dlid;
  return true;
}

// Executes INIT -> RTR -> RTS -> post-RTS verification on one QP slot.
// Any failure AFTER RTR succeeds marks `errored = true` and invokes best-effort `to_err()`
// so a partially transitioned QP is strictly terminal and never retryable.
template <typename ToRtr, typename ToRts, typename VerifyRts, typename ToErr>
inline cuteafd_status_t remote_arena_connect_qp_sequence(
    bool& connected, bool& errored,
    ToRtr to_rtr, ToRts to_rts, VerifyRts verify_rts, ToErr to_err) {
  if (connected || errored) {
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  cuteafd_status_t st = to_rtr();
  if (st != CUTEAFD_STATUS_OK) {
    return st;
  }
  st = to_rts();
  if (st != CUTEAFD_STATUS_OK) {
    errored = true;
    to_err();
    return st;
  }
  st = verify_rts();
  if (st != CUTEAFD_STATUS_OK) {
    errored = true;
    to_err();
    return st;
  }
  connected = true;
  return CUTEAFD_STATUS_OK;
}

// Teardown ordering guard (mirrors rdma_endpoint_destroy.h): destroy every QP
// before destroying the CQ; if any QP fails to destroy, retain the CQ and MRs.
template <typename QpContainer, typename DestroyQp, typename DestroyCq>
inline bool remote_arena_destroy_qps_then_cq(
    QpContainer& qps, void*& cq, DestroyQp destroy_qp, DestroyCq destroy_cq) {
  bool all_qps_destroyed = true;
  for (auto& slot : qps) {
    if (slot != nullptr) {
      if (destroy_qp(slot) == 0) {
        slot = nullptr;
      } else {
        all_qps_destroyed = false;
      }
    }
  }
  if (!all_qps_destroyed) {
    return false;
  }
  if (cq != nullptr) {
    if (destroy_cq(cq) != 0) {
      return false;
    }
    cq = nullptr;
  }
  return true;
}

}  // namespace cuteafd
