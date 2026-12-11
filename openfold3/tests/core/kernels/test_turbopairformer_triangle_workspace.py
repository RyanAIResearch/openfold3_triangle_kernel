from __future__ import annotations

import re
import struct
import unittest
from pathlib import Path

from openfold3.core.kernels.turbopairformer.turbopairformer_triangle_dq_dbias import (
    outer_leaf_for,
    sr_dq_partial_elements,
    sr_workspace_plan,
    workspace_elements,
    workspace_plan,
)


class TurboPairFormerTriangleWorkspaceTest(unittest.TestCase):
    def test_outer_leaf_is_sequence_independent(self):
        for sequence in (1, 17, 65, 383, 384, 640, 768, 769, 2048):
            with self.subTest(sequence=sequence):
                self.assertEqual(outer_leaf_for(sequence), 4)

    def test_workspace_respects_target_budget_above_one_query_tile(self):
        budget = 256 * 1024 * 1024
        for sequence in (65, 384, 640, 768, 1024, 2048, 4096, 8192):
            with self.subTest(sequence=sequence):
                plan = workspace_plan(
                    sequence,
                    4,
                    workspace_budget_bytes=budget,
                )
                minimum_tile_bytes = 4 * 64 * sequence * 2
                self.assertEqual(plan.query_span % 64, 0)
                self.assertGreaterEqual(plan.resident_leaves, 1)
                self.assertLessEqual(
                    plan.elements * 2,
                    max(budget, minimum_tile_bytes),
                )
                self.assertEqual(
                    plan.elements,
                    plan.resident_leaves
                    * plan.batch_chunk
                    * 4
                    * plan.query_span
                    * sequence,
                )

    def test_workspace_budget_accounts_for_flattened_batch(self):
        sequence = 640
        batch = 6
        plan = workspace_plan(
            sequence,
            4,
            batch=batch,
            workspace_budget_bytes=256 * 1024 * 1024,
        )
        self.assertLessEqual(plan.batch_chunk, batch)
        self.assertEqual(
            plan.batch_chunks,
            (batch + plan.batch_chunk - 1) // plan.batch_chunk,
        )
        self.assertLessEqual(plan.elements * 2, 256 * 1024 * 1024)

    def test_query_tile_replaces_the_old_full_plane_lower_bound(self):
        sequence = 8192
        plan = workspace_plan(
            sequence,
            4,
            workspace_budget_bytes=256 * 1024 * 1024,
        )
        old_plane_elements = 4 * sequence * sequence
        self.assertLess(plan.elements, old_plane_elements)
        self.assertEqual(plan.query_span, 64)
        self.assertLessEqual(plan.elements * 2, 256 * 1024 * 1024)

    def test_long_n_plans_reduce_root_waves_without_extra_launch_pairs(self):
        for sequence in (1024, 1536, 2048):
            with self.subTest(sequence=sequence):
                slab = workspace_plan(sequence, 4)
                full = workspace_plan(sequence, 4, debug_full_plane=True)
                self.assertLessEqual(slab.launch_pairs, full.launch_pairs)
                self.assertLessEqual(slab.leaf_waves, full.leaf_waves)
                self.assertLess(slab.query_span, sequence)

    def test_debug_full_plane_preserves_the_old_workspace_shape(self):
        sequence = 641
        batch = 3
        plan = workspace_plan(
            sequence,
            4,
            batch=batch,
            debug_full_plane=True,
        )
        plane_elements = batch * 4 * sequence * sequence
        self.assertTrue(plan.debug_full_plane)
        self.assertEqual(plan.query_span, sequence)
        self.assertEqual(plan.batch_chunk, batch)
        self.assertEqual(plan.elements % plane_elements, 0)

    def test_forced_query_spans_retain_the_same_global_leaf_order(self) -> None:
        sequence = 257
        expected_leaves = list(range((sequence + 3) // 4))
        for query_span in (64, 128, 256, 320):
            with self.subTest(query_span=query_span):
                plan = workspace_plan(
                    sequence,
                    4,
                    workspace_budget_bytes=2 * 1024 * 1024,
                    query_span=query_span,
                )
                observed: list[int] = []
                for leaf_base in range(0, plan.leaves, plan.resident_leaves):
                    wave_leaves = min(
                        plan.resident_leaves,
                        plan.leaves - leaf_base,
                    )
                    observed.extend(range(leaf_base, leaf_base + wave_leaves))
                self.assertEqual(observed, expected_leaves)

    def test_wave_boundaries_preserve_the_fp32_left_fold_bits(self):
        def f32(value: float) -> float:
            return struct.unpack("=f", struct.pack("=f", value))[0]

        leaves = [f32(((-1.0) ** index) * (index + 1) / 257.0) for index in range(193)]

        def fold(wave_size: int) -> bytes:
            root: float | None = None
            for base in range(0, len(leaves), wave_size):
                for value in leaves[base : base + wave_size]:
                    root = value if root is None else f32(root + value)
                # A wave boundary is an FP32 store/reload, not an arithmetic
                # node and therefore cannot change the root bits.
                assert root is not None
                root = f32(root)
            assert root is not None
            return struct.pack("=f", root)

        expected = fold(len(leaves))
        for wave_size in (1, 2, 3, 7, 32, 64, 192, 193):
            with self.subTest(wave_size=wave_size):
                self.assertEqual(fold(wave_size), expected)

    def test_cuda_source_owns_a_fixed_non_atomic_left_fold(self):
        source = (
            Path(__file__).parents[3]
            / "core/kernels/turbopairformer/turbopairformer_triangle_dq_dbias.cu"
        ).read_text()
        start = source.index(
            "__global__ void turbopairformer_dq_dbias_finalize_kernel("
        )
        finalizer = source[start : source.index("\n}", start)]
        self.assertRegex(finalizer, r"float\s+root\[kElements\]\s*;")
        self.assertRegex(
            finalizer,
            r"const int first_leaf\s*=\s*continue_root\s*\?\s*0\s*:\s*1\s*;",
        )
        leaf_loop = re.search(
            r"for\s*\(int leaf\s*=\s*first_leaf;\s*"
            r"leaf\s*<\s*wave_leaves;\s*\+\+leaf\)\s*\{"
            r"(?P<body>.*?)\n  }",
            finalizer,
            re.DOTALL,
        )
        self.assertIsNotNone(leaf_loop)
        assert leaf_loop is not None
        folds = re.findall(
            r"root\[element\]\s*=\s*__fadd_rn\(\s*root\[element\],\s*"
            r"__bfloat162float\((values|leaf_values)\[element\]\)\s*\);",
            leaf_loop.group("body"),
        )
        self.assertCountEqual(folds, ["values", "leaf_values"])
        self.assertEqual(finalizer.count("__fadd_rn("), len(folds))
        # The final wave may contain fewer leaves than the resident capacity.
        # Lock both the bounded active extent and the matching increment so a
        # future rewrite cannot skip the tail or overflow the host loop.
        self.assertIn("const int wave_leaves =", source)
        self.assertIn("std::min(resident_leaves, leaves - leaf_base)", source)
        self.assertIn("leaf_base += wave_leaves", source)
        self.assertNotIn("leaf_base += resident_leaves", source)
        self.assertIn("TaskInGridZ", source)
        self.assertIn("constexpr int kMaxGridYZ = 65535;", source)
        self.assertIn("task_in_grid_z = leaf_tasks <= kMaxGridYZ", source)
        self.assertNotIn("atomicAdd", source)
        self.assertNotIn("semaphore", source.lower())

    def test_sr_query_stripes_preserve_fp32_dkdv_continuation(self):
        source = (
            Path(__file__).parents[3]
            / "core/kernels/turbopairformer/turbopairformer_triangle_dq_dbias.cu"
        ).read_text()
        self.assertIn("float* __restrict__ dk_continuation", source)
        self.assertIn("float* __restrict__ dv_continuation", source)
        self.assertIn("if (query_base != 0)", source)
        self.assertIn("const bool final_query_stripe", source)
        self.assertIn("dk_continuation[index] =", source)
        self.assertIn("dv_continuation[index] =", source)

    def test_sr_plan_chooses_pareto_full_span_without_shape_lookup(self):
        # With compact wave-local dQ partials, N=640 D=32 selects the 2-wave
        # budgeted full-span plan (~759 MiB total) instead of the 1-wave
        # all-resident plan (1500 MiB total).
        d32_plan = sr_workspace_plan(640, 4, 32, outer=640, batch=1)
        self.assertEqual(d32_plan.query_span, 640)
        self.assertEqual(d32_plan.query_stripes, 1)
        self.assertEqual(d32_plan.leaf_waves, 2)
        self.assertLessEqual(d32_plan.elements * 2, 256 * 1024 * 1024)
        self.assertLessEqual(
            sr_dq_partial_elements(640, 4, 32, outer=640, plan=d32_plan) * 2,
            512 * 1024 * 1024,
        )

        # When continuation cost outweighs the extra all-resident wave memory
        # (e.g. N=576 D=64), all-resident promotion still wins cleanly.
        promoted = sr_workspace_plan(576, 4, 64, outer=576, batch=1)
        self.assertEqual(promoted.query_span, 576)
        self.assertEqual(promoted.query_stripes, 1)
        self.assertEqual(promoted.leaf_waves, 1)

        budgeted_full_span = sr_workspace_plan(640, 4, 16, outer=640, batch=1)
        self.assertEqual(budgeted_full_span.query_span, 640)
        self.assertEqual(budgeted_full_span.query_stripes, 1)
        self.assertEqual(budgeted_full_span.leaf_waves, 2)
        self.assertLessEqual(
            budgeted_full_span.elements * 2,
            256 * 1024 * 1024,
        )

        bounded = workspace_plan(640, 4, outer=640, batch=1)
        bounded_total = (
            bounded.elements * 2
            + sr_dq_partial_elements(640, 4, 16, outer=640, plan=bounded) * 2
            + 2 * 640 * 4 * 640 * 16 * 4
        )
        full_span_total = (
            budgeted_full_span.elements * 2
            + sr_dq_partial_elements(640, 4, 16, outer=640, plan=budgeted_full_span)
            * 2
        )
        self.assertEqual(bounded.query_span, 320)
        self.assertLess(full_span_total, bounded_total)

        forced = sr_workspace_plan(640, 4, 32, outer=640, batch=1, query_span=320)
        self.assertEqual(forced.query_span, 320)
        self.assertEqual(forced.query_stripes, 2)

    def test_sr_compact_dq_partials_stay_bounded_across_long_n(self):
        budget = 256 * 1024 * 1024
        for batch, dim, cap_bytes in ((1, 32, 512 * 1024 * 1024), (4, 16, budget)):
            for sequence in (384, 640, 768, 896, 1024, 1152, 1536, 2048):
                with self.subTest(batch=batch, dim=dim, sequence=sequence):
                    plan = sr_workspace_plan(
                        sequence,
                        4,
                        dim,
                        outer=sequence,
                        batch=batch,
                        workspace_budget_bytes=budget,
                    )
                    compact_bytes = (
                        sr_dq_partial_elements(
                            sequence, 4, dim, outer=sequence, plan=plan
                        )
                        * 2
                    )
                    global_bytes = (
                        (sequence // 64) * batch * sequence * 4 * sequence * dim * 2
                    )
                    self.assertLessEqual(compact_bytes, cap_bytes)
                    self.assertLessEqual(compact_bytes, global_bytes)
                    if sequence >= 640:
                        self.assertLess(compact_bytes, global_bytes)

    def test_sr_compact_wave_partitions_cover_both_layouts_disjointly(self):
        batch, outer, heads, sequence, dim = 3, 11, 4, 128, 16
        # Force simultaneous batch_chunks > 1, query_stripes > 1, and leaf_waves > 1
        # with a non-multiple-of-4 outer tail (outer=11 -> 3 leaves, tail outer=3).
        plan = sr_workspace_plan(
            sequence,
            heads,
            dim,
            outer=outer,
            batch=batch,
            workspace_budget_bytes=2 * heads * 64 * sequence * 2,
            query_span=64,
            batch_chunk=2,
        )
        self.assertGreater(plan.batch_chunks, 1)
        self.assertGreater(plan.query_stripes, 1)
        self.assertGreater(plan.leaf_waves, 1)

        total_elements = batch * outer * heads * sequence * dim
        global_plane_stride = heads * sequence * dim
        vecs_per_row = dim // 8
        for is_sequence_major in (False, True):
            head_stride = dim if is_sequence_major else sequence * dim
            row_stride = heads * dim if is_sequence_major else dim
            visited: set[int] = set()
            for batch_base in range(0, batch, plan.batch_chunk):
                active_batch = min(plan.batch_chunk, batch - batch_base)
                for query_base in range(0, sequence, plan.query_span):
                    query_rows = min(plan.query_span, sequence - query_base)
                    for leaf_base in range(0, plan.leaves, plan.resident_leaves):
                        wave_leaves = min(
                            plan.resident_leaves, plan.leaves - leaf_base
                        )
                        outer_base = leaf_base * 4
                        active_outer = min(wave_leaves * 4, outer - outer_base)
                        wave_elements = (
                            active_batch * active_outer * heads * query_rows * dim
                        )
                        for vec in range(wave_elements // 8):
                            elem_in_row = (vec % vecs_per_row) * 8
                            rem = vec // vecs_per_row
                            if is_sequence_major:
                                head = rem % heads
                                rem //= heads
                                q_local = rem % query_rows
                                rem //= query_rows
                            else:
                                q_local = rem % query_rows
                                rem //= query_rows
                                head = rem % heads
                                rem //= heads
                            o_local = rem % active_outer
                            b_local = rem // active_outer
                            global_plane = (batch_base + b_local) * outer + (
                                outer_base + o_local
                            )
                            out_linear = (
                                global_plane * global_plane_stride
                                + head * head_stride
                                + (query_base + q_local) * row_stride
                                + elem_in_row
                            )
                            self.assertNotIn(out_linear, visited)
                            visited.add(out_linear)
            self.assertEqual(len(visited), total_elements // 8)
            self.assertEqual(visited, set(range(0, total_elements, 8)))

    def test_sr_long_n_full_span_dominates_query_stripe_continuation(self):
        budget = 256 * 1024 * 1024
        for sequence in (768, 832, 896, 1024):
            with self.subTest(sequence=sequence):
                generic = workspace_plan(
                    sequence,
                    4,
                    outer=sequence,
                    batch=1,
                    workspace_budget_bytes=budget,
                )
                sr = sr_workspace_plan(
                    sequence,
                    4,
                    32,
                    outer=sequence,
                    batch=1,
                    workspace_budget_bytes=budget,
                )
                generic_total = (
                    generic.elements * 2 + 2 * sequence * 4 * sequence * 32 * 4
                )
                self.assertGreater(generic.query_stripes, 1)
                self.assertEqual(sr.query_span, sequence)
                self.assertEqual(sr.query_stripes, 1)
                self.assertEqual(sr.launch_pairs, generic.launch_pairs)
                self.assertLess(sr.elements * 2, generic_total)
                self.assertLessEqual(sr.elements * 2, budget)

    def test_invalid_dimensions_fail_closed(self):
        for kwargs in (
            {"sequence": 0, "heads": 4},
            {"sequence": 64, "heads": 0},
            {"sequence": 64, "heads": 4, "batch": 0},
            {"sequence": 64, "heads": 65_536},
            {"sequence": 65_535 * 64 + 1, "heads": 4},
            {"sequence": 65_536, "heads": 4, "batch": 65_536},
            {
                "sequence": 64,
                "heads": 4,
                "workspace_budget_bytes": 0,
            },
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                workspace_elements(**kwargs)

    def test_invalid_forced_plans_fail_closed(self):
        for kwargs in (
            {"sequence": 64, "heads": 4, "query_span": 31},
            {"sequence": 64, "heads": 4, "query_span": 0},
            {"sequence": 64, "heads": 4, "batch": 2, "batch_chunk": 3},
            {
                "sequence": 64,
                "heads": 4,
                "query_span": 32,
                "debug_full_plane": True,
            },
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                workspace_plan(**kwargs)


if __name__ == "__main__":
    unittest.main()
