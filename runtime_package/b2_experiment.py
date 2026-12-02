"""Reproduce the frozen B2 batch-level experiment and export its run log."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sys
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
import yaml

RUNTIME_DIR = Path(__file__).resolve().parent
REPO_DIR = RUNTIME_DIR.parent
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from attacks.boundary_attack import DecisionBoundaryAttack
from attacks.oracle import BlackBoxOracle
from attacks.surrogate_transfer import SurrogateTransferAttack
from controller.recall_controller import RecallAwareController
from defenses.afp import AdaptiveFeaturePoisoning
from defenses.feature_squeezing import FeatureSqueezing
from defenses.randomized_smoothing import RandomizedSmoothing

LOGGER = logging.getLogger(__name__)
CONFIG_PATH = RUNTIME_DIR / "configs" / "research_b2.yaml"
CSV_COLUMNS = [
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


class ExperimentCancelled(Exception):
    """Raised when an operator cancels a running B2 evaluation."""


@dataclass(frozen=True)
class RunSpec:
    number: int
    run_id: str
    config_id: str
    defense_id: str
    scenario_id: str
    seed: int


@dataclass
class ExperimentInputs:
    model: Any
    features: list[str]
    modifiable_mask: np.ndarray
    bounds: pd.DataFrame
    afp_profile: pd.DataFrame
    measurement_x: np.ndarray
    measurement_y: np.ndarray
    sample_ids: np.ndarray
    batch_positions: list[tuple[int, np.ndarray]]
    crafting_x: np.ndarray
    crafting_y: np.ndarray
    boundary_reference_x: np.ndarray
    fingerprint: str


def load_b2_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Research protocol must be a mapping: {CONFIG_PATH}")
    return config


def build_run_plan(config: Optional[dict[str, Any]] = None) -> list[RunSpec]:
    if config is None:
        config = load_b2_config()
    protocol = config["protocol"]
    defenses = config["defenses"]
    scenarios = config["scenarios"]
    controllers = config["controllers"]
    primary_seeds = protocol["primary_seeds"]
    sensitivity_seeds = protocol["sensitivity_seeds"]
    plan: list[RunSpec] = []

    def append_run(
        config_id: str,
        defense_id: str,
        scenario: dict[str, Any],
        seed: int,
        run_group: str,
    ) -> None:
        run_number = len(plan) + 1
        run_id = (
            f"{run_group}_{seed}_{scenario['run_token']}_"
            f"{defense_id if defense_id == 'afp' else _defense_run_token(defense_id)}_{config_id}"
        )
        plan.append(
            RunSpec(
                number=run_number,
                run_id=run_id,
                config_id=config_id,
                defense_id=defense_id,
                scenario_id=scenario["id"],
                seed=int(seed),
            )
        )

    for defense_id in defenses:
        for scenario in scenarios:
            for seed in primary_seeds:
                append_run("C1", defense_id, scenario, seed, "primary")

    sensitivity_ids = [config_id for config_id in controllers if config_id != "C1"]
    for defense_id in defenses:
        for config_id in sensitivity_ids:
            for scenario in scenarios:
                for seed in sensitivity_seeds:
                    append_run(config_id, defense_id, scenario, seed, "sensitivity")

    for defense_id in defenses:
        for scenario in scenarios:
            for seed in primary_seeds:
                append_run("Base", defense_id, scenario, seed, "primary")

    return plan


def _defense_run_token(defense_id: str) -> str:
    return {
        "rs": "randomized_smoothing",
        "fs": "feature_squeezing",
    }.get(defense_id, defense_id)


def load_experiment_inputs(
    config: dict[str, Any],
    runtime_dir: Path = RUNTIME_DIR,
) -> ExperimentInputs:
    data_dir = runtime_dir / "expanded_data" / "data"
    x_path = data_dir / "processed" / "X_eval.parquet"
    metadata_path = data_dir / "processed" / "metadata_eval.parquet"
    roles_path = data_dir / "manifests" / "evaluation_roles.csv"
    batches_path = data_dir / "manifests" / "evaluation_batches.csv"
    model_dir = runtime_dir / "model"

    required_paths = [
        x_path,
        metadata_path,
        roles_path,
        batches_path,
        model_dir / "frozen_rf.joblib",
        model_dir / "feature_names.json",
        model_dir / "feature_mask.json",
        model_dir / "training_bounds.parquet",
        model_dir / "afp_benign_profile.parquet",
    ]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required frozen B2 inputs are missing: " + ", ".join(missing))

    X_eval = pd.read_parquet(x_path)
    metadata = pd.read_parquet(metadata_path)
    roles = pd.read_csv(roles_path)
    batch_manifest = pd.read_csv(batches_path)
    batch_size = int(config["protocol"]["batch_size"])
    expected_batches = int(config["protocol"]["expected_batches"])
    expected_rows = int(config["protocol"]["expected_measurement_rows"])

    measurement_rows = batch_manifest.sort_values(
        ["batch_id", "within_batch_position"], kind="stable"
    ).reset_index(drop=True)
    if len(measurement_rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} measurement rows, found {len(measurement_rows)}.")
    if measurement_rows["eval_position"].duplicated().any():
        raise ValueError("The evaluation batch manifest contains duplicate sample positions.")
    if roles["eval_position"].duplicated().any():
        raise ValueError("The evaluation role manifest contains duplicate sample positions.")
    if X_eval.shape[0] != metadata.shape[0]:
        raise ValueError("Feature and metadata row counts do not match.")

    grouped = measurement_rows.groupby("batch_id", sort=True)
    if len(grouped) != expected_batches:
        raise ValueError(f"Expected {expected_batches} source batches, found {len(grouped)}.")
    batch_ids = sorted(int(batch_id) for batch_id in grouped.groups)
    if batch_ids != list(range(1, expected_batches + 1)):
        raise ValueError("Source batch IDs must be the frozen one-based sequence 1 through 144.")
    batch_positions: list[tuple[int, np.ndarray]] = []
    for batch_id, group in grouped:
        if len(group) != batch_size:
            raise ValueError(f"Source batch {batch_id} has {len(group)} rows, expected {batch_size}.")
        positions = group["eval_position"].to_numpy(dtype=np.int64)
        batch_positions.append((int(batch_id), positions))

    measurement_positions = measurement_rows["eval_position"].to_numpy(dtype=np.int64)
    measurement_x = X_eval.iloc[measurement_positions].to_numpy(dtype=np.float32, copy=True)
    measurement_y = metadata.iloc[measurement_positions]["y_binary"].to_numpy(dtype=np.int8)
    sample_ids = measurement_positions

    crafting_positions = roles.loc[roles["role"] == "crafting", "eval_position"].to_numpy(dtype=np.int64)
    role_measurement_positions = roles.loc[
        roles["role"] == "measurement", "eval_position"
    ].to_numpy(dtype=np.int64)
    crafting_labels = metadata.iloc[crafting_positions]["y_binary"].to_numpy(dtype=np.int8)
    benign_crafting = crafting_positions[crafting_labels == 0]
    crafting_set = set(crafting_positions.tolist())
    measurement_set = set(measurement_positions.tolist())
    if crafting_set.intersection(measurement_set):
        raise ValueError("Crafting and measurement pools overlap.")
    if measurement_set != set(role_measurement_positions.tolist()):
        raise ValueError("Evaluation batch manifest disagrees with measurement role assignments.")
    if crafting_set.union(measurement_set) != set(range(len(X_eval))):
        raise ValueError("Crafting and measurement roles do not cover the evaluation dataset.")

    names = json.loads((model_dir / "feature_names.json").read_text(encoding="utf-8"))
    mask_data = json.loads((model_dir / "feature_mask.json").read_text(encoding="utf-8"))
    mask = mask_data["feature_mask"]
    if len(names) != measurement_x.shape[1] or len(mask) != measurement_x.shape[1]:
        raise ValueError("Feature names/mask do not match the evaluation data width.")

    fingerprint = hashlib.sha256()
    for path in required_paths:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                fingerprint.update(chunk)

    contiguous_batches = [
        (
            batch_id,
            np.arange(index * batch_size, (index + 1) * batch_size, dtype=np.int64),
        )
        for index, (batch_id, _) in enumerate(batch_positions)
    ]

    return ExperimentInputs(
        model=joblib.load(model_dir / "frozen_rf.joblib"),
        features=names,
        modifiable_mask=np.asarray(mask, dtype=bool),
        bounds=pd.read_parquet(model_dir / "training_bounds.parquet"),
        afp_profile=pd.read_parquet(model_dir / "afp_benign_profile.parquet"),
        measurement_x=measurement_x,
        measurement_y=measurement_y,
        sample_ids=sample_ids,
        batch_positions=contiguous_batches,
        crafting_x=X_eval.iloc[crafting_positions].to_numpy(dtype=np.float32, copy=True),
        crafting_y=crafting_labels,
        boundary_reference_x=X_eval.iloc[benign_crafting].to_numpy(dtype=np.float32, copy=True),
        fingerprint=fingerprint.hexdigest(),
    )


def _make_defense(inputs: ExperimentInputs, defense_id: str, config: dict[str, Any]) -> Any:
    if defense_id == "afp":
        return AdaptiveFeaturePoisoning(
            inputs.features,
            inputs.modifiable_mask,
            inputs.bounds,
            inputs.afp_profile,
        )
    if defense_id == "rs":
        return RandomizedSmoothing(
            inputs.features,
            inputs.modifiable_mask,
            inputs.bounds,
            ensemble_size=int(config["defenses"]["rs"]["ensemble_size"]),
        )
    if defense_id == "fs":
        return FeatureSqueezing(inputs.features, inputs.modifiable_mask, inputs.bounds)
    raise ValueError(f"Unsupported research defense: {defense_id}")


def _compute_attack_features(
    inputs: ExperimentInputs,
    scenario: dict[str, Any],
    config: dict[str, Any],
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> np.ndarray:
    scenario_id = scenario["id"]
    attack_seed = int(scenario["attack_seed"])
    attacked = inputs.measurement_x.copy()
    attack_positions = np.flatnonzero(inputs.measurement_y == 1)

    if scenario_id == "silent_probing":
        return attacked

    if scenario_id == "surrogate_transfer":
        attack_config = config["attacks"]["surrogate_transfer"]
        oracle = BlackBoxOracle(inputs.model.predict)
        attack = SurrogateTransferAttack(
            inputs.features,
            inputs.modifiable_mask,
            inputs.bounds,
            effective_seed=attack_seed,
        )
        oracle_labels = inputs.model.predict(inputs.crafting_x).astype(np.int8)
        attack.fit_surrogate(inputs.crafting_x, oracle_labels)
        selected_positions = attack_positions
    elif scenario_id == "decision_boundary":
        attack_config = config["attacks"]["decision_boundary"]
        oracle = BlackBoxOracle(
            inputs.model.predict,
            max_queries_per_sample=int(attack_config["max_queries_per_sample"]),
        )
        attack = DecisionBoundaryAttack(
            inputs.features,
            inputs.modifiable_mask,
            inputs.bounds,
            max_queries=int(attack_config["max_queries_per_sample"]),
            binary_search_steps=int(attack_config["binary_search_steps"]),
        )
        n_selected = min(int(attack_config["n_attack_samples"]), len(attack_positions))
        rng = np.random.RandomState(attack_seed)
        selected_positions = np.sort(
            rng.choice(attack_positions, size=n_selected, replace=False)
        )
    else:
        raise ValueError(f"Unsupported attack scenario: {scenario_id}")

    total = len(selected_positions)
    for offset, position in enumerate(selected_positions):
        if cancel_event is not None and cancel_event.is_set():
            raise ExperimentCancelled("Experiment cancelled during attack preparation.")
        original = inputs.measurement_x[position]
        sample_id = int(inputs.sample_ids[position])
        if scenario_id == "surrogate_transfer":
            candidate, _ = attack.generate_candidate(original)
            result = attack.evaluate_transfer(
                candidate,
                original,
                oracle,
                sample_id,
                int(inputs.measurement_y[position]),
            )
        else:
            result = attack.generate(
                original,
                oracle,
                sample_id,
                int(inputs.measurement_y[position]),
                inputs.boundary_reference_x,
            )
        attacked[position] = result.X_adv
        if progress is not None and (offset == total - 1 or (offset + 1) % 25 == 0):
            progress(
                {
                    "phase": "Preparing attack data",
                    "attack_scenario": scenario_id,
                    "attack_completed": offset + 1,
                    "attack_total": total,
                }
            )
    return attacked


def _load_or_prepare_attack(
    inputs: ExperimentInputs,
    scenario: dict[str, Any],
    config: dict[str, Any],
    cache_dir: Path,
    progress: Optional[Callable[[dict[str, Any]], None]],
    cancel_event: Optional[threading.Event],
) -> np.ndarray:
    if scenario["id"] == "silent_probing":
        return inputs.measurement_x

    cache_hash = hashlib.sha256(
        (
            inputs.fingerprint
            + json.dumps(scenario, sort_keys=True)
            + json.dumps(config["attacks"], sort_keys=True)
        ).encode("utf-8")
    ).hexdigest()[:20]
    cache_path = cache_dir / f"{scenario['id']}_{cache_hash}.npy"
    if cache_path.is_file():
        return np.load(cache_path, mmap_mode="r")

    attacked = _compute_attack_features(
        inputs,
        scenario,
        config,
        progress=progress,
        cancel_event=cancel_event,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(cache_path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary_path.open("wb") as handle:
        np.save(handle, attacked, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, cache_path)
    return attacked


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.count_nonzero((y_true == 1) & (y_pred == 1))),
        "FP": int(np.count_nonzero((y_true == 0) & (y_pred == 1))),
        "TN": int(np.count_nonzero((y_true == 0) & (y_pred == 0))),
        "FN": int(np.count_nonzero((y_true == 1) & (y_pred == 0))),
    }


def _metrics_percent(counts: dict[str, int]) -> tuple[str, str, str]:
    precision = counts["TP"] / (counts["TP"] + counts["FP"]) if counts["TP"] + counts["FP"] else 0.0
    recall = counts["TP"] / (counts["TP"] + counts["FN"]) if counts["TP"] + counts["FN"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f"{precision * 100:.2f}", f"{recall * 100:.2f}", f"{f1 * 100:.2f}"


def _evaluate_batch(
    inputs: ExperimentInputs,
    defense: Any,
    defense_id: str,
    noise_token: str,
    seed: int,
    source_batch_id: int,
    batch_x: np.ndarray,
    batch_y: np.ndarray,
    intensity: float,
    config: dict[str, Any],
) -> dict[str, int]:
    defense_config = config["defenses"][defense_id]
    if defense_id == "afp":
        defended, _, _ = defense.defend(
            batch_x,
            intensity,
            float(defense_config["alpha"]),
            seed,
            noise_token,
            source_batch_id,
        )
        predictions = inputs.model.predict(defended)
    elif defense_id == "rs":
        predictions, _ = defense.predict_ensemble(
            batch_x,
            intensity,
            seed,
            noise_token,
            source_batch_id,
            inputs.model.predict,
            chunk_size=len(batch_x),
        )
    elif defense_id == "fs":
        defended, _, _ = defense.defend(
            batch_x,
            intensity,
            seed=seed,
            attack_scenario=noise_token,
            batch_id=source_batch_id,
        )
        predictions = inputs.model.predict(defended)
    else:
        raise ValueError(f"Unsupported research defense: {defense_id}")
    return _confusion_counts(batch_y, np.asarray(predictions, dtype=np.int8))


def run_b2_experiment(
    output_path: Path,
    cache_dir: Path,
    progress: Callable[[dict[str, Any]], None],
    cancel_event: threading.Event,
    runtime_dir: Path = RUNTIME_DIR,
    config: Optional[dict[str, Any]] = None,
) -> Path:
    if config is None:
        config = load_b2_config()
    plan = build_run_plan(config)
    total_batches = len(plan) * int(config["protocol"]["expected_batches"])
    inputs = load_experiment_inputs(config, runtime_dir)
    scenarios = {scenario["id"]: scenario for scenario in config["scenarios"]}
    controller_configs = config["controllers"]
    partial_path = output_path.with_suffix(output_path.suffix + ".partial")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    completed_batches = 0

    progress(
        {
            "phase": "Starting",
            "run_number": 0,
            "total_runs": len(plan),
            "batch_id": 0,
            "total_batches": total_batches,
            "completed_batches": 0,
        }
    )

    with partial_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for run in plan:
            if cancel_event.is_set():
                raise ExperimentCancelled("Experiment cancelled.")

            scenario = scenarios[run.scenario_id]
            progress(
                {
                    "phase": "Preparing attack data",
                    "run_number": run.number,
                    "total_runs": len(plan),
                    "run_id": run.run_id,
                    "attack_scenario": scenario["id"],
                    "batch_id": 0,
                    "total_batches": total_batches,
                    "completed_batches": completed_batches,
                    "attack_completed": 0,
                    "attack_total": 0,
                }
            )
            scenario_features = _load_or_prepare_attack(
                inputs,
                scenario,
                config,
                cache_dir,
                progress,
                cancel_event,
            )
            defense = _make_defense(inputs, run.defense_id, config)
            defense_settings = config["defenses"][run.defense_id]
            base_intensity = float(defense_settings["base_intensity"])
            is_controller_enabled = run.config_id != "Base"
            controller = None
            if is_controller_enabled:
                controller_config = controller_configs[run.config_id]
                controller_defense_config = {
                    **defense_settings,
                    "epsilon_base": base_intensity if run.defense_id == "afp" else defense_settings.get("epsilon_base"),
                    "sigma": base_intensity if run.defense_id == "rs" else defense_settings.get("sigma"),
                    "squeezing_intensity": base_intensity if run.defense_id == "fs" else defense_settings.get("squeezing_intensity"),
                }
                controller = RecallAwareController(
                    controller_config,
                    controller_defense_config,
                    {"afp": "afp", "rs": "randomized_smoothing", "fs": "feature_squeezing"}[run.defense_id],
                    zero_division_value=config["protocol"]["zero_division_value"],
                )
                controller.reset()

            progress(
                {
                    "phase": "Evaluating",
                    "run_number": run.number,
                    "total_runs": len(plan),
                    "run_id": run.run_id,
                    "batch_id": 0,
                    "total_batches": total_batches,
                    "completed_batches": completed_batches,
                }
            )

            for source_batch_id, positions in inputs.batch_positions:
                if cancel_event.is_set():
                    raise ExperimentCancelled("Experiment cancelled.")
                batch_index = source_batch_id - 1
                batch_x = scenario_features[positions]
                batch_y = inputs.measurement_y[positions]
                if controller is None:
                    intensity = base_intensity
                    state_after_batch = "Base"
                else:
                    decision = controller.get_intensity(batch_index)
                    intensity = decision.intensity

                counts = _evaluate_batch(
                    inputs,
                    defense,
                    run.defense_id,
                    scenario["noise_token"],
                    run.seed,
                    batch_index,
                    batch_x,
                    batch_y,
                    intensity,
                    config,
                )
                if controller is not None:
                    update = controller.submit_observations(
                        batch_index,
                        counts["TP"],
                        counts["FN"],
                    )
                    state_after_batch = update.state

                precision, recall, f1 = _metrics_percent(counts)
                writer.writerow(
                    {
                        "Run Number": run.number,
                        "Run ID": run.run_id,
                        "Controller Configuration ID": run.config_id,
                        "Defense Mechanism": defense_settings["label"],
                        "Attack Scenario": scenario["label"],
                        "Seed": run.seed,
                        "Batch ID": source_batch_id,
                        "Source Batch ID": batch_index,
                        "Controller Status": "Enabled" if controller is not None else "Disabled",
                        "Controller Parameter": defense_settings["csv_parameter"],
                        "Controller State After Batch": state_after_batch,
                        "Perturbation Intensity": intensity,
                        "Sample Count": len(batch_y),
                        "TP": counts["TP"],
                        "FP": counts["FP"],
                        "TN": counts["TN"],
                        "FN": counts["FN"],
                        "Precision (%)": precision,
                        "Recall (%)": recall,
                        "F1-Score (%)": f1,
                    }
                )
                handle.flush()
                completed_batches += 1
                progress(
                    {
                        "phase": "Evaluating",
                        "run_number": run.number,
                        "total_runs": len(plan),
                        "run_id": run.run_id,
                        "batch_id": source_batch_id,
                        "total_batches": total_batches,
                        "completed_batches": completed_batches,
                    }
                )

    if completed_batches != total_batches:
        raise RuntimeError(
            f"Run matrix ended with {completed_batches} rows; expected {total_batches}."
        )
    if cancel_event.is_set():
        raise ExperimentCancelled("Experiment cancelled before finalizing the output.")
    os.replace(partial_path, output_path)
    return output_path


class B2ExperimentManager:
    """Runs one full B2 matrix in a worker thread and exposes progress to the UI."""

    def __init__(self, runtime_dir: Path = RUNTIME_DIR, state_dir: Optional[Path] = None):
        self.runtime_dir = runtime_dir
        self.state_dir = state_dir or (REPO_DIR / "runtime_state" / "research_runs")
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._status: dict[str, Any] = {
            "state": "idle",
            "phase": "Idle",
            "run_number": 0,
            "total_runs": len(build_run_plan()),
            "batch_id": 0,
            "total_batches": 0,
            "completed_batches": 0,
            "download_ready": False,
            "error": None,
        }
        self._output_path: Optional[Path] = None

    def status(self) -> dict[str, Any]:
        with self._lock:
            return deepcopy(self._status)

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._status["state"] in ("starting", "running", "cancelling"):
                raise RuntimeError("A B2 experiment is already running.")
            self._cancel_event = threading.Event()
            job_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
            job_dir = self.state_dir / job_id
            self._output_path = job_dir / "B2_Complete_All_Runs.csv"
            self._status = {
                "state": "starting",
                "phase": "Starting",
                "run_number": 0,
                "total_runs": len(build_run_plan()),
                "batch_id": 0,
                "total_batches": 0,
                "completed_batches": 0,
                "download_ready": False,
                "error": None,
                "job_id": job_id,
            }
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(self._output_path, self.state_dir / "attack_cache"),
                name=f"b2-experiment-{job_id}",
                daemon=True,
            )
            self._thread.start()
            return deepcopy(self._status)

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._status["state"] not in ("starting", "running"):
                raise RuntimeError("There is no active B2 experiment to cancel.")
            self._cancel_event.set()
            self._status["state"] = "cancelling"
            self._status["phase"] = "Cancellation requested"
            return deepcopy(self._status)

    def download_path(self) -> Optional[Path]:
        with self._lock:
            if self._status["state"] != "completed" or self._output_path is None:
                return None
            if not self._output_path.is_file():
                return None
            return self._output_path

    def _update_progress(self, progress: dict[str, Any]) -> None:
        with self._lock:
            if self._status["state"] not in ("cancelling", "failed", "cancelled"):
                self._status.update(progress)
                self._status["state"] = "running"

    def _run_worker(self, output_path: Path, cache_dir: Path) -> None:
        try:
            run_b2_experiment(
                output_path,
                cache_dir,
                progress=self._update_progress,
                cancel_event=self._cancel_event,
                runtime_dir=self.runtime_dir,
            )
        except ExperimentCancelled:
            with self._lock:
                self._status["state"] = "cancelled"
                self._status["phase"] = "Cancelled; partial output is not available as a complete result."
        except Exception as error:
            LOGGER.exception("B2 research experiment failed.")
            with self._lock:
                self._status["state"] = "failed"
                self._status["phase"] = "Failed"
                self._status["error"] = str(error)
        else:
            with self._lock:
                self._status["state"] = "completed"
                self._status["phase"] = "Complete"
                self._status["completed_batches"] = self._status["total_batches"]
                self._status["download_ready"] = True


_b2_experiment_manager = B2ExperimentManager()


def get_b2_experiment_manager() -> B2ExperimentManager:
    return _b2_experiment_manager
