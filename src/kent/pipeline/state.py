"""Pipeline state management for prepare_avatar."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

STEP_ORDER = ["download", "vhap", "train", "render", "gt", "cleanup"]


@dataclass
class PipelineState:
    subject_id: str
    sequences: list[str]
    raw_data_dir: str
    vhap_dir: str
    completed_steps: list[str] = field(default_factory=list)
    completed_vhap_sequences: list[str] = field(default_factory=list)

    @property
    def train_output_dir(self) -> str:
        """Training output directory, derived from `sequences` and `vhap_dir`."""
        from kent.pipeline.paths import seqtag_from_sequences
        seqtag = seqtag_from_sequences(self.sequences)
        dataset_dir = Path(self.vhap_dir).parent
        name = f"UNION10_{self.subject_id}_{seqtag}_v16_DS4_whiteBg_staticOffset_maskBelowLine"
        return str(dataset_dir / "train" / name)

    def is_complete(self, step: str) -> bool:
        return step in self.completed_steps

    def mark_complete(self, step: str) -> None:
        if step not in self.completed_steps:
            self.completed_steps.append(step)

    def mark_vhap_sequence_complete(self, seq: str) -> None:
        if seq not in self.completed_vhap_sequences:
            self.completed_vhap_sequences.append(seq)

    def reset_from(self, step: str) -> None:
        """Re-run from `step` inclusive: drop it and all later steps."""
        idx = STEP_ORDER.index(step)
        self.completed_steps = [
            s for s in self.completed_steps if STEP_ORDER.index(s) < idx
        ]
        if idx <= STEP_ORDER.index("vhap"):
            self.completed_vhap_sequences = []

    def save(self, state_path: Path) -> None:
        state_path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, state_path: Path) -> PipelineState:
        data = json.loads(state_path.read_text())
        data.pop("train_output_dir", None)  # computed property; ignore any stored value
        return cls(**data)
