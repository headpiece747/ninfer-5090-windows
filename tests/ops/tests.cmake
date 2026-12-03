add_library(ninfer_op_test_support STATIC "${CMAKE_CURRENT_LIST_DIR}/suite.cpp")
ninfer_test_includes(ninfer_op_test_support)
ninfer_op_oracle_options(ninfer_op_test_support)
target_link_libraries(ninfer_op_test_support PUBLIC ninfer_cpu CUDA::cudart)

ninfer_add_test(ninfer_context_bucket_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/context_bucket.cpp")
target_include_directories(ninfer_context_bucket_test PRIVATE ${PROJECT_SOURCE_DIR}/bench/ops)
set_tests_properties(ninfer_context_bucket_test PROPERTIES LABELS "ops")

ninfer_add_test(ninfer_graph_patch_check_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/graph_patch_check.cu"
  LIBRARIES ninfer_core)
set_tests_properties(ninfer_graph_patch_check_test PROPERTIES LABELS "ops" SKIP_RETURN_CODE 77)

include("${CMAKE_CURRENT_LIST_DIR}/elementwise/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/embedding/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/indexing/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/reduction/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/normalization/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/rope/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sequence/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/sampling/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/quant/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/dynamic_grouped_conv/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/gated_residual/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/loop_message/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/mhc/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/block_attn_res/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/short_conv/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/linear_attention/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/kv_cache/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/softmax_attention/tests.cmake")

# The port's DFlash2 NVFP4 route coverage. The source is this port's own -- upstream
# does not have it -- and the 2026-10-17 merge left it registered nowhere, so the test
# could not run. Restored from f89e05fc.
ninfer_add_op_test(ninfer_dflash2_nvfp4_routes_test
  SOURCES ops/test_dflash2_nvfp4_routes.cpp
  LIBRARIES ninfer_ops)

# Speculative round sparse/greedy acceptance migrated upstream in afeab9fc9 to include/ninfer/ops/sampling.h
# (covered by tests/ops/sampling/vocabulary*.cpp, verification_width.cpp, sequence/verify.cpp, and indexing/gather_remap.cpp).
# Context-KV materialize coverage lives in kv_cache/context_kv_materialize.cpp (via kv_cache/tests.cmake).

# The port's topk_logprobs coverage and perturbation seam. Restored after being
# dropped during upstream's suite reorganisation into ops subdirectories.
ninfer_add_op_test(ninfer_topk_logprobs_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_topk_logprobs.cpp"
  LIBRARIES ninfer_ops)
include("${CMAKE_CURRENT_LIST_DIR}/moe/tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/ple/tests.cmake")
