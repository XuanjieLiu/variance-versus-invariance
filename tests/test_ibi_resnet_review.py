import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ibi_resnet.review import main, review


class CheckpointReviewTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "source"
        (self.run_dir / "snapshots").mkdir(parents=True)
        (self.run_dir / "complete.json").write_text(json.dumps(dict(
            run="source", step=4, best_step=3, count=5)))
        records, decisions = [], {}
        for step, role in [(0, "snapshot"), (1, "snapshot"), (2, "snapshot"),
                           (3, "snapshot"), (4, "snapshot"), (4, "resume")]:
            name = f"snapshots/step_{step}.pt" if role == "snapshot" else "current.pt"
            blob = bytes([step])
            (self.run_dir / name).write_bytes(blob)
            sha = hashlib.sha256(blob).hexdigest()
            records.append(dict(file=name, step=step, role=role, bytes=len(blob),
                                status="HOLD", sha256=sha))
            if step != 2:
                decisions[name] = dict(sha256=sha, decision="keep" if step == 0 else "candidate",
                                       reason="explicit per-file review")
        self.index = self.run_dir / "checkpoint_index.json"
        self.index.write_text(json.dumps(dict(run="source", completed=True, best_step=3,
                                              records=records, pending=["transfer"])))
        self.closed = dict(run="source", decisions=decisions, pending=[],
                           source_accepted=True, downstream_closed=True, closed_dependencies=["transfer"])

    def test_holds(self):
        for change in ({"source_accepted": False}, {"downstream_closed": False},
                       {"pending": ["OOD replay"]}, {"closed_dependencies": []}):
            result = review(self.run_dir, {**self.closed, **change})
            self.assertTrue(all(r["status"] == "HOLD" for r in result["records"]))
        (self.run_dir / "complete.json").unlink()
        self.assertEqual(review(self.run_dir, self.closed)["candidate_bytes"], 0)

    def test_closed_and_integrity(self):
        plan = self.run_dir / "opinions.json"
        plan.write_text(json.dumps(self.closed))
        before = self.index.read_bytes()
        with patch("sys.argv", ["review", str(self.run_dir), "--opinions", str(plan)]):
            main()
        result = json.loads((self.run_dir / "checkpoint_review.json").read_bytes())
        self.assertEqual(self.index.read_bytes(), before)
        self.assertEqual(result["candidate_bytes"], 1)
        self.assertEqual([r["status"] for r in result["records"]],
                         ["KEEP", "CANDIDATE", "HOLD", "HOLD", "HOLD", "HOLD"])
        for r in result["records"]:
            self.assertTrue((self.run_dir / r["file"]).exists())
        (self.run_dir / "current.pt").write_bytes(b"X")
        with self.assertRaisesRegex(ValueError, "changed"):
            review(self.run_dir, self.closed)

    def test_reject_bad_opinion(self):
        for change in ({"reason": "  "}, {"sha256": "stale"}, {"decision": "delete"}):
            decisions = self.closed["decisions"].copy()
            decisions["current.pt"] = {**decisions["current.pt"], **change}
            with self.assertRaises(ValueError):
                review(self.run_dir, {**self.closed, "decisions": decisions})
