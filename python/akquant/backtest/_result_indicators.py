"""回测结果指标、绘图与用户消息 mixin.

从 ``result.py`` 拆出, 由 :class:`akquant.backtest.result.BacktestResult` 继承:
指标定义/实例/点位表, 策略绘图对象表, ``notify`` 用户消息表与指标导出。
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, cast

import pandas as pd

from ..indicator_identity import identity_of, stored_freq_label


class _ResultIndicatorsMixin:
    """指标明细表、绘图对象、用户消息与导出."""

    if TYPE_CHECKING:
        _timezone: str
        _user_messages_rows: List[Dict[str, Any]]
        indicator_outputs: Dict[str, List[Dict[str, Any]]]
        stream_run_id: Optional[str]

        @staticmethod
        def _json_ready_records(frame: pd.DataFrame) -> List[Dict[str, Any]]: ...

    @property
    def drawings(self) -> List[Dict[str, Any]]:
        """回测结束时仍存活的策略绘图对象(self.draw 的最终状态)."""
        return [dict(d) for d in self.indicator_outputs.get("drawings", [])]

    def drawings_df(self) -> pd.DataFrame:
        """绘图对象表; points/style/table 保留为嵌套结构, 不展开."""
        columns = [
            "owner_strategy_id",
            "symbol",
            "drawing_id",
            "kind",
            "pane",
            "points",
            "text",
            "style",
            "table",
            "created_seq",
            "updated_ts",
            "phase",
        ]
        return pd.DataFrame(self.drawings, columns=columns)

    @cached_property
    def indicator_definitions(self) -> pd.DataFrame:
        """Get normalized indicator definition metadata."""
        rows = list(self.indicator_outputs.get("definitions", []))
        columns = [
            "owner_strategy_id",
            "indicator_key",
            "display_name",
            "pane",
            "render_type",
            "unit",
            "precision",
            "color",
            "reference_lines",
            "scale_group",
            # candle 分量的组名与分量名(stream schema 1.6); 其余指标为空串
            "group",
            "role",
            # 驱动周期: None 表示基础行情周期, 否则是 subscribe_bars 的标签(如 "1d")。
            # 新列一律追加在末尾, 不改动已有列的位置。
            "freq",
        ]
        if not rows:
            return pd.DataFrame(columns=columns)
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        # 外部 sink 的旧定义行没有 group/role: 与 recorder 口径一致补空串
        for column in ("group", "role"):
            frame[column] = [
                "" if value is None or value != value else str(value)
                for value in frame[column]
            ]
        # freq 是 nullable 列, 与 group/role 的"空串"不同: None 表示基础行情周期
        # (是一个有意义的取值, 不是"未知")。外部 sink 的旧定义行、1.8 及更早协议的
        # sink 与不带 freq 的手写点都落在这里。NaN 一并归一成 None, 免得 JSON 与
        # parquet 两个出口一个给 null 一个给 NaN。
        # 显式 object: pandas 3 会把 [None, "1d"] 推断成 str 列, None 随之变成 NaN。
        frame["freq"] = pd.Series(
            [stored_freq_label(value) for value in frame["freq"]],
            index=frame.index,
            dtype=object,
        )
        # 身份是 (owner, key); 外部 sink 未带 owner(None/NaN/空串)时按 "_default" 补齐
        frame["owner_strategy_id"] = [
            identity_of({"owner_strategy_id": owner})[0]
            for owner in frame["owner_strategy_id"]
        ]
        frame = (
            frame[columns]
            .sort_values(["owner_strategy_id", "indicator_key"])
            .reset_index(drop=True)
        )
        return cast(pd.DataFrame, frame)

    @cached_property
    def indicator_instances(self) -> pd.DataFrame:
        """Get normalized indicator instance metadata."""
        rows = list(self.indicator_outputs.get("instances", []))
        columns = [
            "instance_id",
            "owner_strategy_id",
            "symbol",
            "indicator_key",
            "meta_json",
        ]
        if not rows:
            return pd.DataFrame(columns=columns)
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = ""
        frame = frame[columns].sort_values(
            ["owner_strategy_id", "symbol", "indicator_key", "instance_id"]
        )
        return cast(pd.DataFrame, frame.reset_index(drop=True))

    @cached_property
    def user_messages(self) -> pd.DataFrame:
        """用户消息（``Strategy.notify``）明细，按会话内序号排序."""
        rows = list(self._user_messages_rows)
        columns = [
            "seq",
            "ts",
            "timestamp_ms",
            "symbol",
            "key",
            "text",
            "level",
            "data",
            "owner_strategy_id",
        ]
        if not rows:
            # 空表也要给出与非空表一致的 dtype: 否则 pd.concat 多份结果时
            # seq 会从 Int64 漂成 object。
            numeric_columns = {"seq", "ts", "timestamp_ms"}
            return pd.DataFrame(
                {
                    column: pd.Series(
                        dtype="Int64" if column in numeric_columns else object
                    )
                    for column in columns
                }
            )
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        frame["seq"] = pd.to_numeric(frame["seq"], errors="coerce").astype("Int64")
        frame["ts"] = pd.to_numeric(frame["ts"], errors="coerce").astype("Int64")
        frame["timestamp_ms"] = pd.to_numeric(
            frame["timestamp_ms"], errors="coerce"
        ).astype("Int64")
        frame = frame[columns].sort_values("seq").reset_index(drop=True)
        return cast(pd.DataFrame, frame)

    @cached_property
    def _indicator_points_df(self) -> pd.DataFrame:
        rows = list(self.indicator_outputs.get("points", []))
        columns = [
            "instance_id",
            "owner_strategy_id",
            "symbol",
            "indicator_key",
            "timestamp",
            "timestamp_ms",
            "value",
            "warmup",
        ]
        if not rows:
            return pd.DataFrame(columns=columns + ["datetime"])
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame.columns:
                frame[column] = None
        frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce").astype(
            "Int64"
        )
        # ``timestamp_ms`` mirrors ``timestamp`` for frontend charting libraries
        # that expect epoch milliseconds; derive it when a legacy payload omits it.
        frame["timestamp_ms"] = pd.to_numeric(
            frame["timestamp_ms"], errors="coerce"
        ).astype("Int64")
        frame["timestamp_ms"] = frame["timestamp_ms"].fillna(
            frame["timestamp"] // 1_000_000
        )
        frame["datetime"] = pd.to_datetime(
            frame["timestamp"],
            unit="ns",
            utc=True,
            errors="coerce",
        ).dt.tz_convert(self._timezone)
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        frame["warmup"] = frame["warmup"].fillna(False).astype(bool)
        frame = frame.sort_values(
            ["owner_strategy_id", "symbol", "indicator_key", "timestamp"]
        ).reset_index(drop=True)
        return cast(pd.DataFrame, frame[columns + ["datetime"]])

    def indicator_df(
        self,
        name: Optional[str] = None,
        symbol: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> pd.DataFrame:
        """Get recorded indicator points as a DataFrame.

        :param owner: 只留该 ``owner_strategy_id`` 的点(主策略的 ``strategy_id``
            或某个 slot / 指标脚本的 key)。
        """
        frame = cast(pd.DataFrame, self._indicator_points_df.copy())
        if frame.empty:
            return cast(pd.DataFrame, frame)
        if name is not None:
            frame = frame.loc[frame["indicator_key"] == str(name)]
        if symbol is not None:
            frame = frame.loc[frame["symbol"] == str(symbol)]
        if owner is not None:
            frame = frame.loc[frame["owner_strategy_id"] == str(owner)]
        return cast(pd.DataFrame, frame.reset_index(drop=True))

    def export_indicators(self, path: str, format: str = "json") -> None:
        """Export indicator outputs to json or a parquet directory bundle."""
        output_format = str(format).strip().lower()
        output_path = Path(path)
        if output_format == "json":
            payload = {
                "run_id": self.stream_run_id,
                "definitions": self._json_ready_records(self.indicator_definitions),
                "instances": self._json_ready_records(self.indicator_instances),
                "points": self._json_ready_records(self._indicator_points_df),
                "drawings": self.drawings,
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # ``ensure_ascii=False`` keeps CJK metadata readable and matches the
            # indicator collection layer, so the export and stream paths agree.
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return
        if output_format == "parquet":
            output_path.mkdir(parents=True, exist_ok=True)
            definitions_frame = self.indicator_definitions.copy()
            if "reference_lines" in definitions_frame.columns:
                definitions_frame["reference_lines"] = definitions_frame[
                    "reference_lines"
                ].map(
                    lambda v: (
                        json.dumps(v, ensure_ascii=False)
                        if isinstance(v, (list, dict))
                        else json.dumps([])
                    )
                )
            definitions_frame.to_parquet(output_path / "definitions.parquet")
            self.indicator_instances.to_parquet(output_path / "instances.parquet")
            self._indicator_points_df.to_parquet(output_path / "points.parquet")
            (output_path / "drawings.json").write_text(
                json.dumps(self.drawings, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return
        raise ValueError("format must be 'json' or 'parquet'")
