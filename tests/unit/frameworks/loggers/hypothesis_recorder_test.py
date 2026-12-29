# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock, sentinel

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tbp.monty.frameworks.experiments.mode import ExperimentMode
from tbp.monty.frameworks.loggers.hypothesis_recorder import HypothesisRecorder
from tbp.monty.frameworks.models.evidence_matching.burst_sampling import (
    BurstSamplingHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.hypotheses_displacer import (
    HypothesisDisplacerTelemetry,
)
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.no_reset_evidence_matching import (
    NoResetEvidenceGraphLM,
)
from tbp.monty.geometry import OrientationMatrix, Rotation


@dataclass
class Scenario:
    """A simulated episode.

    Attributes:
        seed: Seed for evidence, movements and new hypotheses.
        nodes_per_graph: Number of points in each known graph.
        steps: For each step, the graphs whose input channel is usable, or None if the
            learning module does not process the step.
        burst_trigger_slope: Threshold for starting a burst.
        deletion_trigger_slope: Threshold for deleting a hypothesis.
        max_buffered_rows: Number of rows the recorder holds before writing a chunk.
    """

    seed: int
    nodes_per_graph: list[int]
    steps: list[set[int] | None]
    burst_trigger_slope: float
    deletion_trigger_slope: float
    max_buffered_rows: int


@st.composite
def scenario(draw: st.DrawFn) -> Scenario:
    """Generates an episode long enough for deletions and repeated bursts.

    Args:
        draw: The Hypothesis draw function.

    Returns:
        A random episode.
    """
    nodes_per_graph = draw(st.lists(st.integers(1, 6), min_size=1, max_size=3))
    all_graphs = set(range(len(nodes_per_graph)))
    step = st.one_of(
        st.just(all_graphs), st.sets(st.sampled_from(sorted(all_graphs))), st.none()
    )
    return Scenario(
        seed=draw(st.integers(0, 2**32 - 1)),
        nodes_per_graph=nodes_per_graph,
        steps=draw(st.lists(step, min_size=12, max_size=30)),
        burst_trigger_slope=draw(st.floats(0.5, 1.5)),
        deletion_trigger_slope=draw(st.floats(0.0, 1.0)),
        max_buffered_rows=draw(st.integers(1, 200)),
    )


@dataclass
class TrueStep:
    """What the learning module held after a recorded step.

    Attributes:
        step: Step number.
        max_slope: Slope the updater compared with the burst threshold.
        burst_active: Whether new hypotheses were sampled.
        hypotheses: Hypotheses of the graphs that were updated, keyed by graph ID.
        slopes: Their slopes.
        ages: Their ages.
    """

    step: int
    max_slope: float
    burst_active: bool
    hypotheses: dict[str, Hypotheses]
    slopes: dict[str, npt.NDArray[np.float64]]
    ages: dict[str, npt.NDArray[np.int_]]


class SimulatedMonty:
    """Drives a real burst sampling updater with random evidence and movements."""

    def __init__(self, scenario: Scenario) -> None:
        self.rng = np.random.default_rng(scenario.seed)
        self.graph_ids = [f"graph_{i}" for i in range(len(scenario.nodes_per_graph))]
        nodes = dict(zip(self.graph_ids, scenario.nodes_per_graph, strict=True))

        graph_memory = Mock()
        graph_memory.get_memory_ids.return_value = self.graph_ids
        graph_memory.get_input_channels_in_graph.side_effect = lambda g: [g]
        graph_memory.get_locations_in_graph.side_effect = lambda g, _: np.zeros(
            (nodes[g], 3)
        )
        self.updater = BurstSamplingHypothesesUpdater(
            feature_weights={},
            graph_memory=graph_memory,
            max_match_distance=0.01,
            tolerances={},
            evidence_threshold_config="all",
            sampling_multiplier=1,
            burst_trigger_slope=scenario.burst_trigger_slope,
            deletion_trigger_slope=scenario.deletion_trigger_slope,
        )
        self.updater._sample_from_channel = self._new_hypotheses  # type: ignore[method-assign, assignment]
        self.updater._hypotheses_displacer.compute_evidence = self._add_evidence  # type: ignore[method-assign, assignment]

        self.lm = Mock(spec=EvidenceGraphLM)
        self.lm.graph_memory = graph_memory
        self.lm.hypotheses_updater = self.updater
        self.lm.graph_id_to_target = {"graph_0": {"mug"}}
        self.lm.target_to_graph_id = {"mug": {"graph_0"}}
        self.lm._hypotheses = {g: Hypotheses.empty() for g in self.graph_ids}
        self.lm.buffer = Mock()
        self.lm.buffer.last_location = np.zeros(3)

        self.monty = Mock()
        self.monty.learning_modules = [self.lm]
        self.monty.experiment_mode = ExperimentMode.EVAL
        self.monty.step_type = "matching_step"
        self.monty.primary_target = Mock(
            object_name="mug", position=(0.0, 1.5, 0.0), rotation=(1.0, 0.0, 0.0, 0.0)
        )

    def step(self, step: int, usable_graphs: set[int] | None) -> TrueStep | None:
        """Moves the sensor and, if the step is processed, updates the hypotheses.

        Args:
            step: Step number.
            usable_graphs: Graphs with a usable input channel, or None if the step is
                not processed.

        Returns:
            The state after the step, or None if the step is not processed.
        """
        displacement = self.rng.uniform(-0.01, 0.01, 3)
        self.lm.buffer.last_location = self.lm.buffer.last_location + displacement
        for graph_id, hypotheses in self.lm._hypotheses.items():
            self.lm._hypotheses[graph_id] = self.updater.displace_hypotheses(
                hypotheses, displacement, graph_id
            )
        self.lm.buffer.get_last_obs_processed.return_value = usable_graphs is not None
        if usable_graphs is None:
            return None

        features = {
            f"graph_{i}": {"pose_vectors": OrientationMatrix(np.eye(3))}
            for i in usable_graphs
        }
        self.lm.buffer.input_percepts = [
            [
                Mock(
                    sender_id=channel,
                    process_features_in_lm=True,
                    morphological_features={"pose_fully_defined": True},
                )
                for channel in features
            ]
        ]
        updated = []
        with self.updater:
            burst_active = self.updater.sampling_burst_steps > 0
            for graph_id in self.graph_ids:
                after, _ = self.updater.update_evidence(
                    self.lm._hypotheses[graph_id], features, graph_id, 0
                )
                if after is None:
                    continue
                self.lm._hypotheses[graph_id] = after
                updated.append(graph_id)
        trackers = self.updater.evidence_slope_trackers
        return TrueStep(
            step=step,
            max_slope=self.updater.max_slope,
            burst_active=burst_active,
            hypotheses={g: self.lm._hypotheses[g] for g in updated},
            slopes={g: trackers[g].calculate_slopes() for g in updated},
            ages={g: trackers[g].hyp_ages().copy() for g in updated},
        )

    def _new_hypotheses(self, count: int, **_: Any) -> Hypotheses:
        rotations = Rotation.random(count, random_state=int(self.rng.integers(2**31)))
        return Hypotheses(
            evidence=self.rng.uniform(0, 1, count),
            locations=self.rng.uniform(-0.1, 0.1, (count, 3)),
            poses=rotations.as_matrix(),
            possible=np.zeros(count, dtype=np.bool_),
        )

    def _add_evidence(
        self, hypotheses: Hypotheses, **_: Any
    ) -> tuple[Hypotheses, HypothesisDisplacerTelemetry]:
        return (
            Hypotheses(
                evidence=hypotheses.evidence
                + self.rng.uniform(-1, 2, hypotheses.count),
                locations=hypotheses.locations,
                poses=hypotheses.poses,
                possible=hypotheses.possible,
            ),
            HypothesisDisplacerTelemetry(mlh_prediction_error=None),
        )


def call(recorder: HypothesisRecorder, monty: Any, step: int) -> Any:
    return recorder(
        ctx=sentinel.ctx,
        monty=monty,
        supervised_lm_ids=[],
        step=step,
        observations=sentinel.observations,
        actions=sentinel.actions,
    )


def record(scenario: Scenario, output_dir: Path) -> list[TrueStep]:
    """Records a simulated episode.

    Args:
        scenario: The episode to simulate.
        output_dir: Directory to record to.

    Returns:
        The true state after each recorded step.
    """
    simulated = SimulatedMonty(scenario)
    recorder = HypothesisRecorder(str(output_dir), scenario.max_buffered_rows)
    truth = []
    for step, usable_graphs in enumerate(scenario.steps):
        true_step = simulated.step(step, usable_graphs)
        if true_step is not None:
            truth.append(true_step)
        assert call(recorder, simulated.monty, step) is sentinel.actions
    recorder.close()
    return truth


def read(output_dir: Path) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
    """Reads the only recorded episode.

    Args:
        output_dir: Directory of the recording.

    Returns:
        The metadata, and the arrays concatenated over the chunks.
    """
    (metadata_path,) = output_dir.glob("*.json")
    metadata = json.loads(metadata_path.read_text())
    chunks = [np.load(path) for path in sorted(output_dir.glob("*.npz"))]
    assert len(chunks) == metadata["num_chunks"]
    return metadata, {
        name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]
    }


@settings(deadline=None)
@given(scenario=scenario())
def test_recording_matches_the_learning_module(scenario: Scenario) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        truth = record(scenario, Path(tmp))
        metadata, arrays = read(Path(tmp))

    assert metadata["num_steps"] == len(truth)
    np.testing.assert_array_equal(arrays["step"], [t.step for t in truth])
    np.testing.assert_array_equal(
        arrays["burst_active"], [t.burst_active for t in truth]
    )
    np.testing.assert_array_equal(
        arrays["max_slope"], np.array([t.max_slope for t in truth], dtype=np.float32)
    )

    start = 0
    for row, true_step in enumerate(truth):
        for column, graph_id in enumerate(metadata["graph_ids"]):
            count = arrays["counts"][row, column]
            assert arrays["updated"][row, column] == (graph_id in true_step.hypotheses)
            if graph_id not in true_step.hypotheses:
                assert count == 0
                continue
            hypotheses = true_step.hypotheses[graph_id]
            assert count == hypotheses.count
            rows = slice(start, start + count)
            start += count
            np.testing.assert_array_equal(
                arrays["evidence"][rows], hypotheses.evidence.astype(np.float32)
            )
            np.testing.assert_array_equal(
                arrays["slope"][rows], true_step.slopes[graph_id].astype(np.float32)
            )
            np.testing.assert_array_equal(arrays["age"][rows], true_step.ages[graph_id])

            # Rotations are unique, so they tell whether the IDs are right.
            uids = arrays["uid"][rows]
            if count == 0:
                continue
            rotations = Rotation.from_quat(arrays["birth_quat"][uids]).as_matrix()
            np.testing.assert_allclose(rotations, hypotheses.poses, atol=1e-6)

            moved = (
                arrays["sensor_location"][row]
                - arrays["sensor_location"][arrays["birth_row"][uids]]
            )
            np.testing.assert_allclose(
                arrays["birth_location"][uids]
                + np.einsum("nij,nj->ni", rotations, moved),
                hypotheses.locations,
                atol=1e-6,
            )
    assert start == len(arrays["evidence"])


def simple_scenario() -> Scenario:
    return Scenario(
        seed=0,
        nodes_per_graph=[3],
        steps=[{0}] * 3,
        burst_trigger_slope=1.0,
        deletion_trigger_slope=0.5,
        max_buffered_rows=100,
    )


def test_unchanged_ages_during_a_long_burst_are_recorded(tmp_path: Path) -> None:
    scenario = simple_scenario()
    scenario.nodes_per_graph = [1]
    scenario.steps = [{0}] * 12
    # Bursts never stop, and every hypothesis is deleted as soon as it is old enough.
    scenario.burst_trigger_slope = 3.0
    scenario.deletion_trigger_slope = 3.0
    record(scenario, tmp_path)

    _, arrays = read(tmp_path)
    ages = np.split(arrays["age"], np.cumsum(arrays["counts"][:, 0])[:-1])
    for step_ages in ages[4:]:
        np.testing.assert_array_equal(step_ages, [5, 4, 3, 2, 1])
    np.testing.assert_array_equal(arrays["uid"][-5:], [7, 8, 9, 10, 11])


def test_each_episode_gets_its_own_files(tmp_path: Path) -> None:
    recorder = HypothesisRecorder(str(tmp_path))
    for mode in [ExperimentMode.TRAIN, ExperimentMode.EVAL, ExperimentMode.EVAL]:
        simulated = SimulatedMonty(simple_scenario())
        simulated.monty.experiment_mode = mode
        for step in range(3):
            simulated.step(step, {0})
            call(recorder, simulated.monty, step)
    recorder.close()

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "eval_0000_mug.json",
        "eval_0000_mug_000.npz",
        "eval_0001_mug.json",
        "eval_0001_mug_000.npz",
        "train_0000_mug.json",
        "train_0000_mug_000.npz",
    ]
    for path in tmp_path.glob("*.npz"):
        assert np.load(path)["uid"].min() == 0


def test_exploratory_steps_are_not_recorded(tmp_path: Path) -> None:
    simulated = SimulatedMonty(simple_scenario())
    simulated.monty.step_type = "exploratory_step"
    recorder = HypothesisRecorder(str(tmp_path))
    simulated.step(0, {0})
    call(recorder, simulated.monty, 0)
    recorder.close()

    metadata, arrays = read(tmp_path)
    assert metadata["num_steps"] == 0
    assert len(arrays["evidence"]) == 0


@pytest.mark.parametrize(
    ("target", "is_known"), [("mug", True), ("graph_0", True), ("fork", False)]
)
def test_metadata_tells_whether_the_target_is_known(
    tmp_path: Path, target: str, is_known: bool
) -> None:
    simulated = SimulatedMonty(simple_scenario())
    simulated.monty.primary_target.object_name = target
    recorder = HypothesisRecorder(str(tmp_path))
    simulated.step(0, {0})
    call(recorder, simulated.monty, 0)
    recorder.close()

    metadata, _ = read(tmp_path)
    assert metadata["target_is_known"] is is_known
    assert metadata["graph_id_to_target"] == {"graph_0": ["mug"]}


def test_missed_update_raises(tmp_path: Path) -> None:
    simulated = SimulatedMonty(simple_scenario())
    recorder = HypothesisRecorder(str(tmp_path))
    simulated.step(0, {0})
    call(recorder, simulated.monty, 0)
    simulated.step(1, {0})
    simulated.step(2, {0})
    with pytest.raises(RuntimeError, match="Lost track"):
        call(recorder, simulated.monty, 2)


def test_existing_recording_is_not_overwritten(tmp_path: Path) -> None:
    record(simple_scenario(), tmp_path)
    with pytest.raises(FileExistsError):
        HypothesisRecorder(str(tmp_path))


def test_several_learning_modules_are_rejected(tmp_path: Path) -> None:
    simulated = SimulatedMonty(simple_scenario())
    simulated.monty.learning_modules = [simulated.lm, simulated.lm]
    with pytest.raises(ValueError, match="single learning module"):
        call(HypothesisRecorder(str(tmp_path)), simulated.monty, 0)


def test_unsupported_learning_module_is_rejected(tmp_path: Path) -> None:
    simulated = SimulatedMonty(simple_scenario())
    simulated.monty.learning_modules = [Mock(spec=NoResetEvidenceGraphLM)]
    with pytest.raises(TypeError, match="doesn't support"):
        call(HypothesisRecorder(str(tmp_path)), simulated.monty, 0)


def test_unsupported_updater_is_rejected(tmp_path: Path) -> None:
    simulated = SimulatedMonty(simple_scenario())
    simulated.lm.hypotheses_updater = Mock()
    with pytest.raises(TypeError, match="BurstSamplingHypothesesUpdater"):
        call(HypothesisRecorder(str(tmp_path)), simulated.monty, 0)
