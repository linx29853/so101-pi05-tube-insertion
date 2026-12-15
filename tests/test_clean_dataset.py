import unittest

import numpy as np
import pandas as pd

from scripts.clean_dataset import detect_static_segments, plan, validate, window


def episode(state, action=None):
    def samples(x):
        return list(np.repeat(np.asarray(x)[:, None], 6, axis=1))

    return pd.DataFrame(
        {
            "observation.state": samples(state),
            "action": samples(state if action is None else action),
        }
    )


class CleaningTests(unittest.TestCase):
    def test_boundary_intervals(self):
        x = [0] * 31 + [1, 2] + [3] * 31
        spans = detect_static_segments(episode(x), 30)
        self.assertEqual(spans, [(0, 30), (33, 63)])
        self.assertEqual(window(len(x), spans, 30), (15, 49))

    def test_short_and_command_only(self):
        self.assertEqual(detect_static_segments(episode([0] * 30), 30), [])
        self.assertEqual(detect_static_segments(episode([0] * 40, range(40)), 30), [])

    def test_internal_pause(self):
        x = [0] + [1] * 40 + [2]
        spans = detect_static_segments(episode(x), 30)
        self.assertEqual(spans, [(1, 40)])
        self.assertEqual(window(len(x), spans, 30), (0, 42))

    def test_review(self):
        groups = {0: (episode([0] * 50), None, "task")}
        rows = plan(groups)
        self.assertEqual((rows[0]["start"], rows[0]["stop"]), (0, 50))
        validate(rows, groups, True)
        with self.assertRaises(ValueError):
            validate(rows, groups, False)
        rows[0]["decision"] = "exclude"
        with self.assertRaises(ValueError):
            validate(rows, groups, False)
        rows[0]["decision"] = "keep"
        validate(rows, groups, False)
        rows[0]["stop"] = 51
        with self.assertRaises(ValueError):
            validate(rows, groups, False)
