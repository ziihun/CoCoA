"""Exercise the scorers without loading any model."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "predictions.jsonl"
    for name, rows in [
        ("vstar", [dict(test_type="attr", output=i) for i in (0, 1)]),
        ("hr-bench", [dict(category="small", answer=["A", "B"], output=["A", "C"])])
    ]:
        path.write_text("".join(json.dumps(dict(r, model_call_count=7))+"\n" for r in rows))
        score = subprocess.check_output([sys.executable, str(root / f"CoCoA/eval/eval_results_{name}.py"),
                                         "--answers-file", str(path)], text=True)
        assert "50.0" in score and "7.0" in score, score
        print(name, "OK")
