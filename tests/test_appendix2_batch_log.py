import json
import math
from pathlib import Path


DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "frontend"
    / "data"
    / "appendix2_batch_log.json"
)


def test_recorded_appendix_batch_log_is_complete_and_consistent():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    run = data["run"]
    batches = data["batches"]

    assert len(batches) == run["batch_count"] == 144
    assert run["batch_size"] == 500
    assert (run["controller"], run["defense"], run["seed"]) == ("C1", "AFP", 42)

    intensity = run["initial_intensity"]
    for index, batch in enumerate(batches):
        assert batch["batch"] == index + 1
        assert batch["batch_id"] == index
        assert batch["sample_count"] == run["batch_size"]
        assert batch["tp"] + batch["fp"] + batch["tn"] + batch["fn"] == run["batch_size"]

        precision = 100 * batch["tp"] / (batch["tp"] + batch["fp"])
        recall = 100 * batch["tp"] / (batch["tp"] + batch["fn"])
        f1 = 2 * precision * recall / (precision + recall)
        assert batch["precision"] == round(precision, 2)
        assert batch["recall"] == round(recall, 2)
        assert batch["f1"] == round(f1, 2)

        window = batches[max(0, index - run["controller_window"] + 1) : index + 1]
        window_tp = sum(item["tp"] for item in window)
        window_positive = sum(item["tp"] + item["fn"] for item in window)
        rolling_recall = window_tp / window_positive
        expected_state = (
            "Red"
            if rolling_recall < run["r_critical"]
            else "Yellow"
            if rolling_recall < run["r_min"]
            else "Green"
        )
        assert batch["state"] == expected_state
        assert batch["rolling_recall"] == round(rolling_recall * 100, 2)
        assert math.isclose(batch["intensity"], intensity, rel_tol=1e-12, abs_tol=1e-18)

        multiplier = {
            "Red": run["fast_decay"],
            "Yellow": run["slow_decay"],
            "Green": run["growth_factor"],
        }[batch["state"]]
        intensity = min(
            run["intensity_max"],
            max(run["intensity_min"], intensity * multiplier),
        )

    totals = {
        key: sum(batch[key] for batch in batches)
        for key in ("sample_count", "tp", "fp", "tn", "fn")
    }
    assert data["summary"]["sample_count"] == totals["sample_count"]
    assert data["summary"]["tp"] == totals["tp"]
    assert data["summary"]["fp"] == totals["fp"]
    assert data["summary"]["tn"] == totals["tn"]
    assert data["summary"]["fn"] == totals["fn"]
    precision = 100 * totals["tp"] / (totals["tp"] + totals["fp"])
    recall = 100 * totals["tp"] / (totals["tp"] + totals["fn"])
    f1 = 2 * precision * recall / (precision + recall)
    assert data["summary"]["precision"] == round(precision, 2)
    assert data["summary"]["recall"] == round(recall, 2)
    assert data["summary"]["f1"] == round(f1, 2)
