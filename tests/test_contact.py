import json
from dataclasses import replace
from pathlib import Path
import unittest

from so101_grasp.contact import JawSample, first_sustained_contact


class JawContactTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "evidence" / "contact-trace.json"
        trace = json.loads(path.read_text(encoding="utf-8"))
        self.samples = [JawSample(*row[1:]) for row in trace["samples"]]
        self.load = trace["minimum_load"]

    def detect(self, samples):
        return first_sustained_contact(samples, minimum_load=self.load)

    def test_physical_closing_trace(self):
        self.assertIsNone(self.detect(self.samples[:-1]))
        result = self.detect(self.samples)
        self.assertEqual(result, self.samples[-1])
        self.assertEqual((result.position, result.goal, result.load), (1944, 1919, 104))

    def test_a_transient_load_spike_cannot_confirm_contact(self):
        sample = self.samples[-1]
        pulse = [replace(sample, t_ms=i * 75, load=104 if 3 <= i <= 5 else 0)
                 for i in range(10)]
        self.assertIsNone(self.detect(pulse))

    def test_contact_requires_little_encoder_motion(self):
        moving = [replace(self.samples[-1], t_ms=i * 80, position=1960 - i)
                  for i in range(12)]
        self.assertIsNone(self.detect(moving))

    def test_new_goal_or_reached_goal_cannot_borrow_prior_contact(self):
        block = [replace(self.samples[-1], t_ms=i * 100) for i in range(4)]
        self.assertIsNone(self.detect(block + [replace(block[-1], t_ms=410, goal=1918)]))
        self.assertIsNone(self.detect([
            replace(s, position=s.goal + 2) for s in self.samples
        ]))

    def test_stale_window_and_overload(self):
        block = [replace(self.samples[-1], t_ms=i * 100) for i in range(4)]
        self.assertIsNone(self.detect(block + [replace(block[-1], t_ms=1500)]))
        with self.assertRaisesRegex(ValueError, "operating limit"):
            self.detect([replace(self.samples[-1], current=43)])
        with self.assertRaisesRegex(ValueError, "operating limit"):
            self.detect([replace(s, current=23) for s in block])
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.detect(block + [block[-1]])
