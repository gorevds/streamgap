"""Public JSON interface, malformed data and backwards-compatible examples."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from streamgap.__main__ import evaluate


BASE = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((BASE/"examples"/(name+".json")).read_text(encoding="utf-8"))


class CliTests(unittest.TestCase):
    def test_examples(self):
        for name in ("early-eos","batch","bounds","explain","plan","queue","replay","timing","tighten",
                     "blocks","capacities","rank","exposure","probe",
                     "tail","reclaim","promises","preview","admissions"):
            obj = example(name)
            record = json.dumps(obj)
            out = evaluate(obj)
            self.assertEqual(json.dumps(obj),record)
            result = subprocess.run([sys.executable,"-B","-m","streamgap"],
                                   text=True,input=record,capture_output=True,check=True)
            self.assertEqual(json.loads(result.stdout),json.loads(json.dumps(out)))
        self.assertEqual(evaluate(example("explain"))["conflict"]["step"],6)
        self.assertEqual(evaluate(example("timing"))["observed"]["gap_misses"],1)

    def test_queue_examples_with_and_without_assertions(self):
        # Interpreter optimization must not remove admissions or installations.
        for module, expected in (
            ("background", "first token at 35 ticks including four ticks of overhead"),
            ("commitments", "complete 3 steps 70 ticks"),
            ("decision_time", "second output deadline met at 49 ticks"),
        ):
            with self.subTest(module=module):
                outputs = []
                for flags in ([], ["-O"]):
                    result = subprocess.run(
                        [sys.executable, "-B", *flags, "-m", "examples." + module],
                        cwd=BASE, capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(expected, result.stdout)
                    outputs.append(result.stdout)
                self.assertEqual(*outputs)

    def test_live_and_sizing(self):
        self.assertEqual(evaluate(example("rank"))["rank_limit"],979)
        self.assertEqual(evaluate(example("capacities"))["ranges"],
                         ({"minimum":4096,"maximum":4096},
                          {"minimum":9010,"maximum":None}))
        self.assertEqual(evaluate(example("exposure"))["steps"],262)
        self.assertEqual(evaluate(example("blocks"))["steps"],4100)
        obj = example("probe")
        self.assertIs(evaluate(obj)["meets"],True)
        self.assertIsNone(evaluate(obj|{"max_cells":16})["meets"])
        obj["guard"]["memory"] += 16
        self.assertIs(evaluate(obj)["meets"],False)
        obj["guard"]["slots"] += 1
        self.assertIs(evaluate(obj)["meets"],True)

    def test_invalid(self):
        for obj in ({},[],{"mode":"typo"},example("explain")|{"wrong":1},
                    example("blocks")|{"memory":100},
                    example("probe")|{"prefix":42},
                    example("rank")|{"unknown":True},
                    example("capacities")|{"sequences":4},
                    example("plan")|{"steps":[False]},
                    example("replay")|{"details":1},
                    example("queue")|{"targets":[100]}):
            with self.assertRaises((ValueError,TypeError)):
                evaluate(obj)
        for literal in ('{"mode":"plan","mode":null}','{"guard":NaN}'):
            result = subprocess.run([sys.executable,"-B","-m","streamgap"],
                                   text=True,input=literal,capture_output=True)
            self.assertEqual(result.returncode,2)
            self.assertNotIn("Traceback",result.stderr)

    def test_promised_and_interrupted(self):
        self.assertEqual(evaluate(example("tail"))["extra_slots"],16)
        mixed=example("tail")|dict(policy="mixed",gap_ticks=1)
        self.assertEqual(evaluate(mixed)["late_single"],0)
        self.assertEqual(evaluate(example("preview"))["action"]["chunk"],1)
        self.assertEqual(evaluate(example("promises"))["first"],[2,2])
        self.assertIsNone(evaluate(example("promises")|{"max_nodes":1})["feasible"])
        self.assertEqual(evaluate(example("reclaim"))["services"][-1]["first"],2)
        for item in (example("tail")|{"gap_ticks":1},example("preview")|{"first_steps":2},
                     example("reclaim")|{"discard_limit":-1},mixed|{"gap_ticks":None}):
            with self.assertRaises((ValueError,TypeError)):
                evaluate(item)

    def test_adjustment(self):
        request = example("plan")|{"changes":[{"step":1,"available":0},
                                               {"step":3,"available":1}]}
        answer = evaluate(request)
        self.assertEqual(answer["adjustments"][0]["chunk"],0)
        self.assertEqual(answer["adjustments"][1]["earliest"],3)


if __name__=="__main__":
    unittest.main()
