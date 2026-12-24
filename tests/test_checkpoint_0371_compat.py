"""旧 schema 存档被当前版本明确拒绝（checkpoint schema v2 迁移）."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _checkpoint_0371 import PHASE2, SYMBOL, minute_bars
from akquant import run_from_checkpoint

FIXTURE = Path(__file__).parent / "fixtures" / "checkpoint_0371_minute.pkl"


def test_resume_minute_checkpoint_from_0371_rejected(tmp_path: Path) -> None:
    """载入 0.3.71 存档：报 schema 版本不兼容并提示重新运行回测生成 checkpoint."""
    ckpt = tmp_path / "ckpt.pkl"
    shutil.copy(FIXTURE, ckpt)
    with pytest.raises(ValueError, match="Checkpoint schema 版本不兼容") as exc_info:
        run_from_checkpoint(
            checkpoint_path=str(ckpt),
            data=minute_bars(*PHASE2),
            symbols=[SYMBOL],
            show_progress=False,
        )
    assert "重新运行回测生成 checkpoint" in str(exc_info.value)
