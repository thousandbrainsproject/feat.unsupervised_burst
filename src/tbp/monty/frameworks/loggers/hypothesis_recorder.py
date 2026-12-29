# Copyright 2026 Thousand Brains Project
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt

from tbp.monty.context import RuntimeContext
from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.experiments.hooks import StepHook
from tbp.monty.frameworks.models.abstract_monty_classes import Monty, Observations
from tbp.monty.frameworks.models.evidence_matching.burst_sampling import (
    BurstSamplingHypothesesUpdater,
)
from tbp.monty.frameworks.models.evidence_matching.channels import (
    all_usable_input_channels,
)
from tbp.monty.frameworks.models.evidence_matching.hypotheses import Hypotheses
from tbp.monty.frameworks.models.evidence_matching.learning_module import (
    EvidenceGraphLM,
)
from tbp.monty.frameworks.models.monty_base import MontyBase
from tbp.monty.frameworks.models.no_reset_evidence_matching import (
    NoResetEvidenceGraphLM,
)
from tbp.monty.geometry import Rotation

__all__ = ["HypothesisRecorder", "HypothesisRecording"]


@dataclass
class _GraphState:
    """What the recorder remembers about a graph's hypotheses between steps.

    Attributes:
        uids: IDs of the graph's hypotheses, in the updater's order.
        ages: Ages of the same hypotheses.
        ids_to_retain: Indices of the hypotheses the updater keeps at its next update.
    """

    uids: npt.NDArray[np.uint32]
    ages: npt.NDArray[np.int_]
    ids_to_retain: npt.NDArray[np.int_]

    @classmethod
    def empty(cls) -> Self:
        """Return the state of a graph without hypotheses."""
        return cls(
            uids=np.empty(0, dtype=np.uint32),
            ages=np.empty(0, dtype=np.int_),
            ids_to_retain=np.empty(0, dtype=np.int_),
        )


@dataclass
class _Episode:
    """The recording of the current episode.

    Attributes:
        name: Prefix of the episode's file names.
        metadata: Contents of the episode's JSON file.
        graph_ids: Graphs known at the start of the episode.
        states: Per-graph state, keyed by graph ID.
        num_steps: Number of steps recorded so far.
        num_births: Number of hypotheses created so far, and so the next free ID.
        num_chunks: Number of chunks written so far.
        burst_steps_left: Burst steps left after the last recorded step.
        buffered_rows: Number of hypothesis rows in `buffer`.
        buffer: Arrays that are not written yet, keyed by array name.
    """

    name: str
    metadata: dict[str, Any]
    graph_ids: list[str]
    states: dict[str, _GraphState]
    num_steps: int = 0
    num_births: int = 0
    num_chunks: int = 0
    burst_steps_left: int = 0
    buffered_rows: int = 0
    buffer: defaultdict[str, list[Any]] = field(
        default_factory=lambda: defaultdict(list)
    )


class HypothesisRecorder(StepHook):
    """Records the evidence, slope and age of every hypothesis at every matching step.

    The recording is meant for choosing the `BurstSamplingHypothesesUpdater`
    thresholds. It only reads from Monty, and supports experiments with a single
    `EvidenceGraphLM` that uses that updater.

    Each episode is written to `output_dir` as `<mode>_<episode>_<object>.json`, with
    the target, the known graphs and the updater's parameters, and one or more
    `<mode>_<episode>_<object>_<chunk>.npz`. Concatenating an array over the chunks
    gives the whole episode:

    - One entry per hypothesis and step, ordered by step, then by graph:
      `evidence`, `slope` (NaN at age 1), `age` and `uid`.
    - One row per step and one column per graph: `counts`, the number of hypotheses,
      which splits the arrays above, and `updated`, which is False if the graph got no
      usable input, so that its hypotheses were not updated and are left out.
    - One entry per step: `step`, `max_slope`, `burst_active`, `sensor_location` and
      `pose_fully_defined`.
    - One entry per hypothesis, at index `uid`: `birth_row`, the index of the recorded
      step at which it was created, `birth_location` and `birth_quat` (scalar-first).

    A hypothesis's rotation R never changes, so its location at a later step is
    `birth_location + R @ (sensor_location - sensor_location[birth_row])`.

    `max_slope` is the value the updater compared with `burst_trigger_slope` at that
    step, so it comes from the slopes of the previous step. In the same way,
    hypotheses are deleted because of their slope at the last step they appear in.

    `HypothesisRecording` reads an episode back.
    """

    def __init__(self, output_dir: str, max_buffered_rows: int = 5_000_000) -> None:
        """Initialize the recorder.

        Args:
            output_dir: Directory to write to. Must not contain a recording yet.
            max_buffered_rows: Number of hypothesis rows to hold in memory before
                writing a chunk. A row takes 14 bytes.

        Raises:
            FileExistsError: If `output_dir` already contains a recording.
        """
        self._output_dir = Path(output_dir)
        if any(self._output_dir.glob("*.npz")):
            raise FileExistsError(f"{output_dir} already contains a recording")
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._max_buffered_rows = max_buffered_rows
        self._episode: _Episode | None = None
        self._episode_counts: defaultdict[str, int] = defaultdict(int)

    def __call__(
        self: Self,
        ctx: RuntimeContext,  # noqa: ARG002
        monty: Monty,
        supervised_lm_ids: list[str],  # noqa: ARG002
        step: int,
        observations: Observations,  # noqa: ARG002
        actions: list[Action],
    ) -> list[Action]:
        """Record the step if the learning module updated its hypotheses.

        Args:
            ctx: The runtime context.
            monty: The Monty model.
            supervised_lm_ids: The list of supervised learning module IDs.
            step: The current step. Step 0 starts a new episode.
            observations: The observations provided to the Monty model.
            actions: The actions output by the Monty model.

        Returns:
            The actions, unchanged.
        """
        model = cast("MontyBase", monty)
        lm, updater = _supported_learning_module(model)
        if step == 0 or self._episode is None:
            self._finish_episode()
            self._episode = self._start_episode(model, lm, updater)
        if model.step_type == "matching_step" and lm.buffer.get_last_obs_processed():
            self._record_step(self._episode, lm, updater, step)
        return actions

    def close(self) -> None:
        """Write the last episode."""
        self._finish_episode()

    def _start_episode(
        self,
        monty: MontyBase,
        lm: EvidenceGraphLM,
        updater: BurstSamplingHypothesesUpdater,
    ) -> _Episode:
        mode = str(monty.experiment_mode)
        number = self._episode_counts[mode]
        self._episode_counts[mode] += 1

        target = monty.primary_target
        assert target is not None, "The target is set before the first step"
        graph_ids = list(lm.graph_memory.get_memory_ids())
        metadata = {
            "mode": mode,
            "episode": number,
            "target": target.object_name,
            "target_position": [float(x) for x in target.position],
            "target_quat": [float(x) for x in target.rotation],
            "target_is_known": (
                target.object_name in graph_ids
                or target.object_name in lm.target_to_graph_id
            ),
            "graph_ids": graph_ids,
            "graph_id_to_target": {
                graph_id: sorted(targets)
                for graph_id, targets in lm.graph_id_to_target.items()
            },
            "updater": {
                "burst_trigger_slope": updater.burst_trigger_slope,
                "deletion_trigger_slope": updater.deletion_trigger_slope,
                "sampling_burst_duration": updater.sampling_burst_duration,
                "sampling_multiplier": updater.sampling_multiplier,
            },
        }
        return _Episode(
            name=f"{mode}_{number:04d}_{target.object_name}",
            metadata=metadata,
            graph_ids=graph_ids,
            states={graph_id: _GraphState.empty() for graph_id in graph_ids},
        )

    def _record_step(
        self,
        episode: _Episode,
        lm: EvidenceGraphLM,
        updater: BurstSamplingHypothesesUpdater,
        step: int,
    ) -> None:
        percepts = [p for p in lm.buffer.input_percepts[-1] if p.process_features_in_lm]
        features = {p.sender_id: p.morphological_features for p in percepts}
        counts = []
        updated = []
        for graph_id in episode.graph_ids:
            # The updater skips graphs without a usable input channel. Unchanged ages
            # don't show this: they also repeat while a long burst adds as many
            # hypotheses as are deleted.
            channels = lm.graph_memory.get_input_channels_in_graph(graph_id)
            is_updated = bool(all_usable_input_channels(features, channels))
            updated.append(is_updated)
            counts.append(
                self._record_graph(episode, lm, updater, graph_id) if is_updated else 0
            )

        buffer = episode.buffer
        buffer["counts"].append(counts)
        buffer["updated"].append(updated)
        buffer["step"].append(step)
        buffer["max_slope"].append(updater.max_slope)
        # The updater has already counted this step down, so a burst was active if
        # steps were left before it, or if this step started a new burst.
        buffer["burst_active"].append(
            episode.burst_steps_left > 0
            or updater.max_slope <= updater.burst_trigger_slope
        )
        buffer["sensor_location"].append(np.array(lm.buffer.last_location))
        buffer["pose_fully_defined"].append(
            all(f["pose_fully_defined"] for f in features.values())
        )
        episode.burst_steps_left = updater.sampling_burst_steps
        episode.num_steps += 1
        episode.buffered_rows += sum(counts)
        if episode.buffered_rows >= self._max_buffered_rows:
            self._write_chunk(episode)

    def _record_graph(
        self,
        episode: _Episode,
        lm: EvidenceGraphLM,
        updater: BurstSamplingHypothesesUpdater,
        graph_id: str,
    ) -> int:
        """Buffer a graph's hypotheses after they were updated.

        Args:
            episode: The current episode.
            lm: The learning module.
            updater: The learning module's hypotheses updater.
            graph_id: The graph to record.

        Returns:
            The number of hypotheses.

        Raises:
            RuntimeError: If the hypotheses can't be matched to those of the previous
                step.
        """
        tracker = updater.evidence_slope_trackers[graph_id]
        state = episode.states[graph_id]
        # Copied because the tracker changes its ages in place.
        ages = tracker.hyp_ages().copy()

        # The updater keeps the retained hypotheses in order and appends the new ones.
        hypotheses = lm._hypotheses[graph_id]
        kept_uids = state.uids[state.ids_to_retain]
        num_kept = len(kept_uids)
        is_consistent = np.array_equal(
            ages[:num_kept], state.ages[state.ids_to_retain] + 1
        ) and np.all(ages[num_kept:] == 1)
        if not is_consistent or len(ages) != hypotheses.count:
            raise RuntimeError(f"Lost track of the hypotheses of {graph_id}")

        num_new = len(ages) - num_kept
        new_uids = np.arange(
            episode.num_births, episode.num_births + num_new, dtype=np.uint32
        )
        uids = np.concatenate([kept_uids, new_uids])
        if num_new > 0:
            self._record_births(episode, hypotheses, num_kept)

        buffer = episode.buffer
        buffer["evidence"].append(np.array(hypotheses.evidence, dtype=np.float32))
        buffer["slope"].append(tracker.calculate_slopes().astype(np.float32))
        buffer["age"].append(ages.astype(np.uint16))
        buffer["uid"].append(uids)

        # The updater makes the same call, on the same values, at its next update.
        ids_to_retain = (
            tracker.select_hypotheses(updater.deletion_trigger_slope).ids_to_retain
            if len(ages) > 0
            else np.empty(0, dtype=np.int_)
        )
        episode.states[graph_id] = _GraphState(uids, ages, ids_to_retain)
        return len(ages)

    def _record_births(
        self, episode: _Episode, hypotheses: Hypotheses, first_new: int
    ) -> None:
        rotations = Rotation.from_matrix(hypotheses.poses[first_new:])
        num_new = hypotheses.count - first_new
        buffer = episode.buffer
        buffer["birth_row"].append(np.full(num_new, episode.num_steps, dtype=np.int32))
        buffer["birth_location"].append(
            np.array(hypotheses.locations[first_new:], dtype=np.float32)
        )
        buffer["birth_quat"].append(rotations.as_quat().astype(np.float32))
        episode.num_births += num_new

    def _finish_episode(self) -> None:
        if self._episode is None:
            return
        episode = self._episode
        self._episode = None
        # Written even if it is empty, so that every episode has at least one chunk.
        if episode.buffer or episode.num_chunks == 0:
            self._write_chunk(episode)
        metadata = {
            **episode.metadata,
            "num_steps": episode.num_steps,
            "num_chunks": episode.num_chunks,
        }
        path = self._output_dir / f"{episode.name}.json"
        path.write_text(json.dumps(metadata, indent=2))

    def _write_chunk(self, episode: _Episode) -> None:
        buffer = episode.buffer
        num_steps = len(buffer["step"])
        shape = (num_steps, len(episode.graph_ids))

        def concatenate(
            name: str, dtype: npt.DTypeLike, width: tuple[int, ...] = ()
        ) -> npt.NDArray[Any]:
            return np.concatenate([np.empty((0, *width), dtype=dtype), *buffer[name]])

        np.savez_compressed(
            self._output_dir / f"{episode.name}_{episode.num_chunks:03d}.npz",
            evidence=concatenate("evidence", np.float32),
            slope=concatenate("slope", np.float32),
            age=concatenate("age", np.uint16),
            uid=concatenate("uid", np.uint32),
            counts=np.array(buffer["counts"], dtype=np.int32).reshape(shape),
            updated=np.array(buffer["updated"], dtype=np.bool_).reshape(shape),
            step=np.array(buffer["step"], dtype=np.int32),
            max_slope=np.array(buffer["max_slope"], dtype=np.float32),
            burst_active=np.array(buffer["burst_active"], dtype=np.bool_),
            sensor_location=np.array(
                buffer["sensor_location"], dtype=np.float64
            ).reshape(num_steps, 3),
            pose_fully_defined=np.array(buffer["pose_fully_defined"], dtype=np.bool_),
            birth_row=concatenate("birth_row", np.int32),
            birth_location=concatenate("birth_location", np.float32, (3,)),
            birth_quat=concatenate("birth_quat", np.float32, (4,)),
        )
        episode.num_chunks += 1
        episode.buffered_rows = 0
        episode.buffer.clear()


def _supported_learning_module(
    monty: MontyBase,
) -> tuple[EvidenceGraphLM, BurstSamplingHypothesesUpdater]:
    """Return the only learning module and its updater, if the recorder supports them.

    Args:
        monty: The Monty model.

    Returns:
        The learning module and its hypotheses updater.

    Raises:
        ValueError: If there are several learning modules.
        TypeError: If the learning module or its updater is not supported.
    """
    if len(monty.learning_modules) != 1:
        raise ValueError("HypothesisRecorder supports a single learning module")
    lm = monty.learning_modules[0]
    # NoResetEvidenceGraphLM carries hypotheses over between episodes.
    if not isinstance(lm, EvidenceGraphLM) or isinstance(lm, NoResetEvidenceGraphLM):
        raise TypeError(f"HypothesisRecorder doesn't support {type(lm).__name__}")
    updater = lm.hypotheses_updater
    if not isinstance(updater, BurstSamplingHypothesesUpdater):
        raise TypeError(
            "HypothesisRecorder needs a BurstSamplingHypothesesUpdater, not "
            f"{type(updater).__name__}"
        )
    return lm, updater


@dataclass
class HypothesisRecording:
    """An episode written by `HypothesisRecorder`.

    Attributes:
        metadata: Contents of the episode's JSON file.
        arrays: The recorded arrays, described in `HypothesisRecorder`.
        row: For each hypothesis and step, the index of the recorded step.
        graph: For each hypothesis and step, the index of the graph in
            `metadata["graph_ids"]`.
    """

    metadata: dict[str, Any]
    arrays: dict[str, npt.NDArray[Any]]
    row: npt.NDArray[np.int_]
    graph: npt.NDArray[np.int_]

    @classmethod
    def load(cls, metadata_path: Path) -> Self:
        """Load an episode.

        Args:
            metadata_path: Path of the episode's JSON file. Its chunks must be in the
                same directory.

        Returns:
            The recording.
        """
        metadata = json.loads(metadata_path.read_text())
        chunks = []
        for i in range(metadata["num_chunks"]):
            chunk_path = metadata_path.with_name(f"{metadata_path.stem}_{i:03d}.npz")
            with np.load(chunk_path) as chunk:
                chunks.append(dict(chunk))
        arrays = {
            name: np.concatenate([chunk[name] for chunk in chunks])
            for name in chunks[0]
        }
        counts = arrays["counts"]
        rows, graphs = np.indices(counts.shape)
        return cls(
            metadata=metadata,
            arrays=arrays,
            row=np.repeat(rows.ravel(), counts.ravel()),
            graph=np.repeat(graphs.ravel(), counts.ravel()),
        )

    def locations(self, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
        """Compute hypothesis locations in their graph's reference frame.

        Args:
            mask: Which hypotheses and steps to compute the location for, as a mask
                over the per-hypothesis arrays.

        Returns:
            Locations of shape (N, 3), accurate to about a micrometer.
        """
        uids = self.arrays["uid"][mask]
        if len(uids) == 0:
            return np.empty((0, 3))
        sensor_locations = self.arrays["sensor_location"]
        moved = (
            sensor_locations[self.row[mask]]
            - sensor_locations[self.arrays["birth_row"][uids]]
        )
        rotations = Rotation.from_quat(self.arrays["birth_quat"][uids])
        return self.arrays["birth_location"][uids] + rotations.apply(moved)
