"""Tests for aggregate_to_level function in seg_confusion_by_level module."""

import pytest
import pandas as pd
import numpy as np

from nrseabee.utils.util_metrics import aggregate_to_level


class TestMixedLevelAggregation:
    """Tests for aggregating mixed-level confusion matrices."""

    @pytest.fixture
    def mixed_level_confusion_matrix(self):
        """Create a mixed-level confusion matrix with 2, 4, and 6-digit codes."""
        classes = [
            "10",
            "11",
            "1010",
            "1011",
            "1101",
            "1111",
            "101010",
            "101011",
            "101110",
            "101111",
            "110101",
            "110111",
            "111110",
            "111111",
        ]
        data = np.array(
            [
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 10
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 11
                [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 1010
                [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 1011
                [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # 1101
                [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],  # 1111
                [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # 101010
                [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],  # 101011
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],  # 101110
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # 101111
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],  # 110101
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],  # 110111
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # 111110
                [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1],  # 111111
            ]
        )
        return pd.DataFrame(data, index=classes, columns=classes)

    def test_aggregate_to_level1(self, mixed_level_confusion_matrix):
        """Test aggregation to level_1 (2-digit codes)."""
        df_l1 = aggregate_to_level(mixed_level_confusion_matrix, "level_1")

        expected_classes = ["10", "11"]
        expected_data = np.array(
            [
                [11, 3],
                [3, 11],
            ]
        )
        expected = pd.DataFrame(expected_data, index=expected_classes, columns=expected_classes)

        pd.testing.assert_frame_equal(df_l1, expected)

    def test_aggregate_to_level2(self, mixed_level_confusion_matrix):
        """Test aggregation to level_2 (4-digit codes)."""
        df_l2 = aggregate_to_level(mixed_level_confusion_matrix, "level_2")

        expected_classes = ["1010", "1011", "1101", "1111"]
        expected_data = np.array(
            [
                [4, 2, 0, 0],
                [0, 4, 2, 0],
                [0, 0, 4, 2],
                [2, 0, 0, 4],
            ]
        )
        expected = pd.DataFrame(expected_data, index=expected_classes, columns=expected_classes)

        pd.testing.assert_frame_equal(df_l2, expected)

    def test_aggregate_to_level3(self, mixed_level_confusion_matrix):
        """Test aggregation to level_3 (6-digit codes)."""
        df_l3 = aggregate_to_level(mixed_level_confusion_matrix, "level_3")

        expected_classes = ["101010", "101011", "101110", "101111", "110101", "110111", "111110", "111111"]
        expected_data = np.array(
            [
                [1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 1, 0],
                [0, 0, 0, 0, 0, 0, 1, 1],
                [1, 0, 0, 0, 0, 0, 0, 1],
            ]
        )
        expected = pd.DataFrame(expected_data, index=expected_classes, columns=expected_classes)

        pd.testing.assert_frame_equal(df_l3, expected)
