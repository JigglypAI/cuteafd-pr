# Both exporters must specialize the same payload ABI. A native pair tag
# requires FP32. Builds containing only older codes keep their current ABI.
if(CUTEAFD_EXPERT_FAMILIES MATCHES ":exl3-k(q|4q)[0-9kpq]+-fitq($|;)")
  if(DEFINED CUTEAFD_FITQ_SROW_BYTES AND NOT CUTEAFD_FITQ_SROW_BYTES STREQUAL "4")
    message(FATAL_ERROR "Native FITQ pairs require FP32 fitq_srow")
  endif()
  set(CUTEAFD_FITQ_SROW_BYTES 4)
endif()
if(DEFINED CUTEAFD_FITQ_SROW_BYTES AND NOT CUTEAFD_FITQ_SROW_BYTES MATCHES "^[24]$")
  message(FATAL_ERROR "CUTEAFD_FITQ_SROW_BYTES must be 2 or 4")
endif()
