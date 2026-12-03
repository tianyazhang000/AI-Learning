# KQSFAV 回归 case 明细（78 条）

| # | case | 状态 | 说明 |
|---:|---|---|---|
| 1 | `test_kv_quant_sparse_flash_attention_vllm` | PASSED | A5 通过 |
| 2 | `test_a5_c8_lse[16-4096-2048]` | PASSED | A5 通过 |
| 3 | `test_a5_c8_lse[16-1024-512]` | PASSED | A5 通过 |
| 4 | `test_a5_c8_lse[16-128-32]` | PASSED | A5 通过 |
| 5 | `test_a5_c8_lse[16-128-0]` | PASSED | A5 通过 |
| 6 | `test_a5_c8_lse[32-4096-2048]` | PASSED | A5 通过 |
| 7 | `test_a5_c8_lse[32-1024-512]` | PASSED | A5 通过 |
| 8 | `test_a5_c8_lse[32-128-32]` | PASSED | A5 通过 |
| 9 | `test_a5_c8_lse[32-128-0]` | PASSED | A5 通过 |
| 10 | `test_a5_c8_lse[64-4096-2048]` | PASSED | A5 通过 |
| 11 | `test_a5_c8_lse[64-1024-512]` | PASSED | A5 通过 |
| 12 | `test_a5_c8_lse[64-128-32]` | PASSED | A5 通过 |
| 13 | `test_a5_c8_lse[64-128-0]` | PASSED | A5 通过 |
| 14 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 15 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 16 | `test_rope0_compact_matches_padded_bitwise[False-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 17 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 18 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 19 | `test_rope0_compact_matches_padded_bitwise[False-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 20 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 21 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 22 | `test_rope0_compact_matches_padded_bitwise[True-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 23 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 24 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 25 | `test_rope0_compact_matches_padded_bitwise[True-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 26 | `test_rope_uniform_attention_and_lse[False-0-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 27 | `test_rope_uniform_attention_and_lse[False-0-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 28 | `test_rope_uniform_attention_and_lse[False-0-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 29 | `test_rope_uniform_attention_and_lse[False-0-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 30 | `test_rope_uniform_attention_and_lse[False-0-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 31 | `test_rope_uniform_attention_and_lse[False-0-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 32 | `test_rope_uniform_attention_and_lse[False-64-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 33 | `test_rope_uniform_attention_and_lse[False-64-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 34 | `test_rope_uniform_attention_and_lse[False-64-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 35 | `test_rope_uniform_attention_and_lse[False-64-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 36 | `test_rope_uniform_attention_and_lse[False-64-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 37 | `test_rope_uniform_attention_and_lse[False-64-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 38 | `test_rope_uniform_attention_and_lse[True-0-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 39 | `test_rope_uniform_attention_and_lse[True-0-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 40 | `test_rope_uniform_attention_and_lse[True-0-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 41 | `test_rope_uniform_attention_and_lse[True-0-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 42 | `test_rope_uniform_attention_and_lse[True-0-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 43 | `test_rope_uniform_attention_and_lse[True-0-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 44 | `test_rope_uniform_attention_and_lse[True-64-dtype0-bsnd_page_tail]` | PASSED | A5 通过 |
| 45 | `test_rope_uniform_attention_and_lse[True-64-dtype0-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 46 | `test_rope_uniform_attention_and_lse[True-64-dtype0-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 47 | `test_rope_uniform_attention_and_lse[True-64-dtype1-bsnd_page_tail]` | PASSED | A5 通过 |
| 48 | `test_rope_uniform_attention_and_lse[True-64-dtype1-tnd_page_block_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 49 | `test_rope_uniform_attention_and_lse[True-64-dtype1-tnd_packed_tail]` | SKIPPED | A5 要求 sparse_block_size=1；该 TND 用例用 2/16，跳过 |
| 50 | `test_a5_address_precompute_sparse_count_boundaries[0-127]` | PASSED | A5 通过 |
| 51 | `test_a5_address_precompute_sparse_count_boundaries[0-128]` | PASSED | A5 通过 |
| 52 | `test_a5_address_precompute_sparse_count_boundaries[0-129]` | PASSED | A5 通过 |
| 53 | `test_a5_address_precompute_sparse_count_boundaries[0-257]` | PASSED | A5 通过 |
| 54 | `test_a5_address_precompute_sparse_count_boundaries[64-127]` | PASSED | A5 通过 |
| 55 | `test_a5_address_precompute_sparse_count_boundaries[64-128]` | PASSED | A5 通过 |
| 56 | `test_a5_address_precompute_sparse_count_boundaries[64-129]` | PASSED | A5 通过 |
| 57 | `test_a5_address_precompute_sparse_count_boundaries[64-257]` | PASSED | A5 通过 |
| 58 | `test_a5_split_g_address_paths[0]` | PASSED | A5 通过 |
| 59 | `test_a5_split_g_address_paths[64]` | PASSED | A5 通过 |
| 60 | `test_a5_address_precompute_non_power_of_two_page_fallback[0]` | PASSED | A5 通过 |
| 61 | `test_a5_address_precompute_non_power_of_two_page_fallback[64]` | PASSED | A5 通过 |
| 62 | `test_rope_graph_capture_replay[False-0-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 63 | `test_rope_graph_capture_replay[False-0-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 64 | `test_rope_graph_capture_replay[False-64-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 65 | `test_rope_graph_capture_replay[False-64-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 66 | `test_rope_graph_capture_replay[True-0-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 67 | `test_rope_graph_capture_replay[True-0-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 68 | `test_rope_graph_capture_replay[True-64-dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 69 | `test_rope_graph_capture_replay[True-64-dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |
| 70 | `test_rope_invalid_shape_or_dimension[-1-512-528]` | PASSED | A5 通过 |
| 71 | `test_rope_invalid_shape_or_dimension[32-544-592]` | PASSED | A5 通过 |
| 72 | `test_rope_invalid_shape_or_dimension[128-640-784]` | PASSED | A5 通过 |
| 73 | `test_rope_invalid_shape_or_dimension[0-576-528]` | PASSED | A5 通过 |
| 74 | `test_rope_invalid_shape_or_dimension[0-512-656]` | PASSED | A5 通过 |
| 75 | `test_rope_invalid_shape_or_dimension[64-512-656]` | PASSED | A5 通过 |
| 76 | `test_rope_invalid_shape_or_dimension[64-576-528]` | PASSED | A5 通过 |
| 77 | `test_rope0_python_quant_cache_attention_pipeline[dtype0]` | SKIPPED | A2/A3-only；A5 跳过 |
| 78 | `test_rope0_python_quant_cache_attention_pipeline[dtype1]` | SKIPPED | A2/A3-only；A5 跳过 |

合计：44 PASSED，34 SKIPPED，0 FAILED/ERROR。

说明：本表是 2026-11-18 在 device 6 上用 `fp8-precompute-v1` 最佳版本跑完整现有 KQSFAV 测试文件的结果；
A2/A3-only 与 sparse_block_size>1 的 TND 用例在 A5 上按测试自身 marker 跳过，不是失败。
