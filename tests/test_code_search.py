import unittest

from coding_assistant.code_index import IndexedBlock
from coding_assistant.code_search import rank_code_blocks


class CodeSearchTests(unittest.TestCase):
    def test_ranks_by_cosine_and_limits_results_to_three(self) -> None:
        """Rank vectors with different lengths and directions.
        Verify stable ties, the result limit and invalid query handling.
        """
        blocks = [
            IndexedBlock("z.py", "parallel_later", 8, 10, "a", [2.0, 0.0]),
            IndexedBlock("b.py", "diagonal", 4, 5, "b", [800.0, 800.0]),
            IndexedBlock("a.py", "parallel_earlier", 1, 2, "c", [0.01, 0.0]),
            IndexedBlock("c.py", "opposite", 1, 2, "d", [-9.0, 0.0]),
            IndexedBlock("a.py", "zero", 4, 5, "e", [0.0, 0.0]),
        ]
        self.assertEqual(
            rank_code_blocks(blocks, [1.0, 0.0]),
            [
                {"name": "parallel_earlier", "path": "a.py", "start_line": 1, "end_line": 2},
                {"name": "parallel_later", "path": "z.py", "start_line": 8, "end_line": 10},
                {"name": "diagonal", "path": "b.py", "start_line": 4, "end_line": 5},
            ],
        )
        self.assertEqual(rank_code_blocks(blocks[-1:], [1.0, 0.0]), [])
        for invalid, reason in (
            ([0.0, 0.0], "nonzero magnitude"),
            ([1.0], "different dimensions"),
        ):
            with self.subTest(query=invalid), self.assertRaisesRegex(ValueError, reason):
                rank_code_blocks(blocks, invalid)
