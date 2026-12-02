from collections import Counter
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from runtime_package.b2_experiment import (
    B2ExperimentManager,
    CSV_COLUMNS,
    build_run_plan,
    load_b2_config,
    _metrics_percent,
)
import runtime_package.b2_experiment as b2_experiment


def test_b2_run_plan_covers_primary_sensitivity_and_base_conditions():
    plan = build_run_plan()

    assert len(plan) == 252
    assert [run.number for run in plan] == list(range(1, 253))
    assert len({run.run_id for run in plan}) == 252
    assert plan[0].run_id == "primary_42_SilentProbing_afp_C1"
    assert plan[45].run_id == "sensitivity_42_SilentProbing_afp_C2"
    assert plan[207].run_id == "primary_42_SilentProbing_afp_Base"
    assert plan[-1].run_id == "primary_46_DecisionBoundary_feature_squeezing_Base"

    counts = Counter(run.config_id for run in plan)
    assert counts == {
        "Base": 45,
        "C1": 45,
        "C2": 27,
        "C3": 27,
        "C4": 27,
        "C5": 27,
        "C6": 27,
        "C7": 27,
    }


def test_research_protocol_is_separate_from_live_controller_settings():
    config = load_b2_config()

    assert config["protocol"]["batch_size"] == 500
    assert config["protocol"]["expected_batches"] == 144
    assert config["protocol"]["primary_seeds"] == [42, 43, 44, 45, 46]
    assert config["protocol"]["sensitivity_seeds"] == [42, 43, 44]
    assert config["controllers"]["C1"]["growth_factor"] == 1.05
    assert config["defenses"]["afp"]["intensity_min"] == 0.0
    assert config["defenses"]["rs"]["intensity_min"] == 0.0


def test_export_schema_and_batch_metrics_match_reference_format():
    assert CSV_COLUMNS == [
        "Run Number",
        "Run ID",
        "Controller Configuration ID",
        "Defense Mechanism",
        "Attack Scenario",
        "Seed",
        "Batch ID",
        "Source Batch ID",
        "Controller Status",
        "Controller Parameter",
        "Controller State After Batch",
        "Perturbation Intensity",
        "Sample Count",
        "TP",
        "FP",
        "TN",
        "FN",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)",
    ]
    assert _metrics_percent({"TP": 69, "FP": 0, "TN": 414, "FN": 17}) == (
        "100.00",
        "80.23",
        "89.03",
    )
    assert _metrics_percent({"TP": 0, "FP": 0, "TN": 3, "FN": 0}) == (
        "0.00",
        "0.00",
        "0.00",
    )


def test_boundary_attack_oracle_uses_configured_query_budget():
    config = load_b2_config()
    scenario = next(
        scenario for scenario in config["scenarios"]
        if scenario["id"] == "decision_boundary"
    )
    feature_names = [f"feature_{index}" for index in range(78)]
    inputs = b2_experiment.ExperimentInputs(
        model=SimpleNamespace(
            predict=lambda samples: np.zeros(len(samples), dtype=np.int8)
        ),
        features=feature_names,
        modifiable_mask=np.zeros(78, dtype=bool),
        bounds=pd.DataFrame(
            {
                "train_min": np.zeros(78),
                "train_max": np.ones(78),
            }
        ),
        afp_profile=pd.DataFrame(),
        measurement_x=np.zeros((1, 78), dtype=np.float32),
        measurement_y=np.array([1], dtype=np.int8),
        sample_ids=np.array([1]),
        batch_positions=[],
        crafting_x=np.empty((0, 78), dtype=np.float32),
        crafting_y=np.empty(0, dtype=np.int8),
        boundary_reference_x=np.empty((0, 78), dtype=np.float32),
        fingerprint="test",
    )

    attacked = b2_experiment._compute_attack_features(inputs, scenario, config)

    assert attacked.shape == (1, 78)
    assert np.array_equal(attacked, inputs.measurement_x)


def test_randomized_smoothing_processes_each_scoring_batch_in_one_chunk():
    class RecordingSmoother:
        chunk_size = None

        def predict_ensemble(
            self,
            samples,
            sigma,
            seed,
            attack_scenario,
            batch_id,
            predict_func,
            chunk_size=100,
        ):
            self.chunk_size = chunk_size
            return np.array([0, 1, 0], dtype=np.int8), None

    config = load_b2_config()
    defense = RecordingSmoother()
    batch_x = np.zeros((3, 78), dtype=np.float32)
    batch_y = np.array([0, 1, 1], dtype=np.int8)
    inputs = SimpleNamespace(model=SimpleNamespace(predict=lambda samples: samples))

    counts = b2_experiment._evaluate_batch(
        inputs,
        defense,
        "rs",
        "SilentProbingScenario",
        42,
        0,
        batch_x,
        batch_y,
        config["defenses"]["rs"]["base_intensity"],
        config,
    )

    assert defense.chunk_size == len(batch_x)
    assert counts == {"TP": 1, "FP": 0, "TN": 1, "FN": 1}


def test_status_identifies_run_being_prepared(monkeypatch, tmp_path):
    config = load_b2_config()
    run = b2_experiment.RunSpec(
        number=1,
        run_id="primary_42_DecisionBoundary_afp_C1",
        config_id="C1",
        defense_id="afp",
        scenario_id="decision_boundary",
        seed=42,
    )
    progress_events = []

    monkeypatch.setattr(b2_experiment, "build_run_plan", lambda config: [run])
    monkeypatch.setattr(
        b2_experiment,
        "load_experiment_inputs",
        lambda config, runtime_dir: object(),
    )

    def fail_attack_preparation(*args, **kwargs):
        raise RuntimeError("attack preparation failed")

    monkeypatch.setattr(b2_experiment, "_load_or_prepare_attack", fail_attack_preparation)

    with pytest.raises(RuntimeError, match="attack preparation failed"):
        b2_experiment.run_b2_experiment(
            tmp_path / "output.csv",
            tmp_path / "cache",
            progress_events.append,
            threading.Event(),
            runtime_dir=tmp_path,
            config=config,
        )

    preparing = next(
        event for event in progress_events
        if event["phase"] == "Preparing attack data"
    )
    assert preparing["run_number"] == 1
    assert preparing["run_id"] == run.run_id
    assert preparing["attack_scenario"] == "decision_boundary"


def test_manager_publishes_download_only_after_runner_completes(monkeypatch, tmp_path):
    def fake_run(output_path, cache_dir, progress, cancel_event, runtime_dir):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text("complete", encoding="utf-8")
        progress(
            {
                "phase": "Evaluating",
                "run_number": 252,
                "total_runs": 252,
                "batch_id": 144,
                "total_batches": 36288,
                "completed_batches": 36288,
            }
        )
        return output_path

    monkeypatch.setattr(b2_experiment, "run_b2_experiment", fake_run)
    manager = B2ExperimentManager(runtime_dir=tmp_path, state_dir=tmp_path / "runs")

    assert manager.download_path() is None
    manager.start()
    assert manager._thread is not None
    manager._thread.join(timeout=5)

    status = manager.status()
    assert status["state"] == "completed"
    assert status["download_ready"] is True
    assert manager.download_path() is not None
