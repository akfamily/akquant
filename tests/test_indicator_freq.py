"""指标驱动周期 freq: 定义列、流字段与复盘过滤 (issue #497).

``Strategy.I(freq="1d")`` 声明的是由日线窗口驱动的指标, 但此前
``BacktestResult.indicator_definitions`` 不导出该周期: 复盘端分不清"基础周期"与
"窗口周期", 日线复盘会把 1min 指标的整天点位折叠成当天最后一个值(时间轴按日)
再画出来 —— 那既不是日线指标, 也不再是分钟指标。这里钉住三件事: 定义列的
nullable 语义、流字段(1.9), 以及复盘出口的按周期过滤。
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import akquant as aq
import pandas as pd
import pytest
from akquant import Bar, Strategy, run_backtest
from akquant.indicator_identity import normalize_freq_label, stored_freq_label
from akquant.indicator_recording import IndicatorRecorder
from akquant.lwc._indicators import to_lwc_indicator_series, to_lwc_update
from akquant.lwc._payload import build_review_payload

SYMBOL = "FREQ"
DAYS = ["2024-01-02", "2024-01-03", "2024-01-04"]
PER_DAY = 6


def _bars() -> pd.DataFrame:
    """跨 3 个交易日、每天 6 根 1min bar."""
    rows: List[Dict[str, Any]] = []
    for day_index, day in enumerate(DAYS):
        for minute in range(PER_DAY):
            ts = pd.Timestamp(day) + pd.Timedelta(minutes=30 * minute)
            close = 10.0 + day_index + minute * 0.1
            rows.append(
                {
                    "timestamp": ts.tz_localize("UTC"),
                    "symbol": SYMBOL,
                    "open": close,
                    "high": close + 0.2,
                    "low": close - 0.2,
                    "close": close,
                    "volume": 100.0,
                }
            )
    return pd.DataFrame(rows)


def _daily_market_data() -> pd.DataFrame:
    """把同一份 1min 行情按日聚合, 模拟复盘端的 resample_daily."""
    frame = _bars().set_index("timestamp")
    daily = frame.resample("1D").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    daily = daily.dropna()
    daily["symbol"] = SYMBOL
    return daily


class MTF(Strategy):
    """1min 基础周期指标 + 1d 窗口周期指标, 同一次回测里共存."""

    def __init__(self) -> None:
        """在 __init__ 里订阅窗口周期(窗口订阅只在此处合法)."""
        super().__init__()
        self.subscribe_bars("1d")

    def on_start(self) -> None:
        """同时声明基础周期指标与 1d 窗口周期指标."""
        self.ma_min = self.I(aq.SMA(1), name="ma_min", plot=True)
        self.ma_day = self.I(aq.SMA(2), name="ma_day", freq="1d", plot=True)


def _run(strategy_cls: type = MTF, **kwargs: Any) -> Any:
    """跑一段最小多周期回测."""
    return run_backtest(
        strategy=strategy_cls,
        data=_bars(),
        symbols=[SYMBOL],
        initial_cash=100000.0,
        freq="1min",
        show_progress=False,
        timezone="UTC",
        **kwargs,
    )


# --------------------------------------------------------------- 标签归一


#: 归一规则只有"去空白、转小写", 空值为 None; 不做等价换算。
FREQ_LABEL_CASES = [
    (None, None),
    ("", None),
    ("   ", None),
    ("1D", "1d"),
    (" 5min ", "5min"),
    (" 5MIN ", "5min"),
    ("1H", "1h"),
    ("2h", "2h"),
    # 基础行情本身是周线/月线时, 手写标注仍然合法(只是不能用来声明窗口订阅)
    ("1W", "1w"),
    ("1mon", "1mon"),
    # 已知且保留的口径: 不做等价换算, 与 subscribe_bars 的标签一致
    ("60min", "60min"),
    ("1440min", "1440min"),
    # "1M" 转小写后是 "1m"; 月线请写 "1mon"
    ("1M", "1m"),
]

NON_STRING_FREQS = [5, True, 1.5, b"1d", ("1d",), pd.Timedelta("1D")]


@pytest.mark.parametrize(("raw", "expected"), FREQ_LABEL_CASES)
def test_normalize_freq_label(raw: Any, expected: Any) -> None:
    """``I(freq=)`` 与手写 ``record_indicator(freq=)`` 存下的标签必须逐字相同."""
    assert normalize_freq_label(raw) == expected
    # 读回存档定义的宽松包装对字符串与 None 的结果相同
    assert stored_freq_label(raw) == expected


@pytest.mark.parametrize("bad", NON_STRING_FREQS + [float("nan")])
def test_normalize_freq_label_rejects_non_string(bad: Any) -> None:
    """非字符串不再被悄悄转成字符串(``5`` -> ``"5"``、``True`` -> ``"true"``)."""
    with pytest.raises(TypeError, match="freq"):
        normalize_freq_label(bad)


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA, pd.NaT])
def test_stored_freq_label_folds_missing_values(missing: Any) -> None:
    """读回 parquet 的定义里空值是 NaN(或 NA): 读回路径归一成 None."""
    assert stored_freq_label(missing) is None


@pytest.mark.parametrize("bad", NON_STRING_FREQS)
def test_stored_freq_label_rejects_non_string(bad: Any) -> None:
    """读回路径只放宽缺失值, 其他非字符串照样报错."""
    with pytest.raises(TypeError, match="freq"):
        stored_freq_label(bad)


@pytest.mark.parametrize("kind", ["backtest", "live", "strategy"])
def test_record_entry_points_reject_non_string_freq(kind: str) -> None:
    """三个写入入口对非字符串周期都报错, 不落成 ``"5"`` 这样的标签."""
    from akquant.live._stream_sink import StreamingIndicatorSink

    if kind == "strategy":

        class Bad(Strategy):
            def on_bar(self, bar: Bar) -> None:
                self.record_indicator("bad", 1.0, freq=5)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="freq"):
            _run(Bad)
        return
    sink: Any = (
        IndicatorRecorder()
        if kind == "backtest"
        else StreamingIndicatorSink(lambda event: None)
    )
    with pytest.raises(TypeError, match="freq"):
        sink.record(
            name="x",
            value=1.0,
            symbol=SYMBOL,
            timestamp=1,
            owner_strategy_id="_default",
            freq=5,
        )


def test_every_reader_applies_the_same_freq_rule() -> None:
    """定义表、适配层、过滤集合与增量更新读到的周期是同一个归一结果."""
    nan = float("nan")
    result = _run()
    rows = [dict(row) for row in result.indicator_outputs["definitions"]]
    for row in rows:
        row["freq"] = " 1D " if row["indicator_key"] == "ma_day" else nan
    result.indicator_outputs = dict(result.indicator_outputs, definitions=rows)
    result.__dict__.pop("indicator_definitions", None)

    # 定义表: 外部采集器给的大写标签与 NaN
    defs = result.indicator_definitions
    assert dict(zip(defs["indicator_key"], defs["freq"])) == {
        "ma_day": "1d",
        "ma_min": None,
    }
    # 适配层的 series 与过滤集合(集合元素同样归一)
    segment = build_review_payload(
        result, _daily_market_data(), indicator_freqs=(" 1D ",)
    )["symbols"][0]
    assert [
        (item["indicator_key"], item["freq"]) for item in segment["indicators"]
    ] == [("ma_day", "1d")]
    segment = build_review_payload(
        result, _daily_market_data(), indicator_freqs=("", None)
    )["symbols"][0]
    assert [
        (item["indicator_key"], item["freq"]) for item in segment["indicators"]
    ] == [("ma_min", None)]
    # 增量更新
    for raw, expected in ((" 1D ", "1d"), ("", None), (None, None), (nan, None)):
        update = to_lwc_update(
            {
                "type": "point",
                "indicator": {
                    "indicator_key": "ma_day",
                    "timestamp_ms": 1000,
                    "value": 1.0,
                    "freq": raw,
                },
            }
        )
        assert update is not None and update["freq"] == expected, raw


def test_freq_filter_rejects_non_string_items() -> None:
    """过滤集合的元素只能是字符串或 None."""
    with pytest.raises(TypeError, match="freq"):
        to_lwc_indicator_series([], [], SYMBOL, True, freqs=(5,))  # type: ignore[arg-type]


# --------------------------------------------------------------- 列序


#: 加 ``freq`` 之前的定义列, 顺序不得变动
DEFINITION_COLUMNS_BEFORE_FREQ = [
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
    "group",
    "role",
]


def test_freq_is_appended_as_last_definition_column(tmp_path: Path) -> None:
    """``freq`` 追加在最后一列, 原有列的顺序不变; 空表与导出同."""
    expected = DEFINITION_COLUMNS_BEFORE_FREQ + ["freq"]
    result = _run()
    assert list(result.indicator_definitions.columns) == expected

    empty = _run(Strategy)
    assert list(empty.indicator_definitions.columns) == expected

    result.export_indicators(str(tmp_path / "ind.json"))
    exported = json.loads((tmp_path / "ind.json").read_text(encoding="utf-8"))
    assert [list(row) for row in exported["definitions"]] == [expected, expected]

    result.export_indicators(str(tmp_path / "bundle"), format="parquet")
    loaded = pd.read_parquet(tmp_path / "bundle" / "definitions.parquet")
    assert list(loaded.columns) == expected
    rows = loaded.to_dict("records")
    # parquet 读回的空值不是 None: 读回路径照样认作基础周期
    series = to_lwc_indicator_series(
        [{str(key): value for key, value in row.items()} for row in rows],
        result.indicator_outputs["points"],
        SYMBOL,
        intraday=True,
    )
    assert {item["indicator_key"]: item["freq"] for item in series} == {
        "ma_day": "1d",
        "ma_min": None,
    }


# --------------------------------------------------------------- 定义列


def test_definitions_expose_nullable_freq_column() -> None:
    """``indicator_definitions`` 增加 nullable ``freq`` 列: None 表示基础周期."""
    defs = _run().indicator_definitions

    assert "freq" in list(defs.columns)
    by_key = dict(zip(defs["indicator_key"], defs["freq"]))
    assert by_key["ma_day"] == "1d"
    # 基础周期是 None 而不是空串: 它是一个有意义的取值, 与 group/role 的
    # "空串=不适用"不同。
    assert by_key["ma_min"] is None


def test_declared_freq_label_is_normalized_into_definitions() -> None:
    """``I(freq="5MIN")`` 落库是规范标签 ``"5min"``, 过滤端不必猜大小写."""

    class Probe(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("5min")

        def on_start(self) -> None:
            self.w = self.I(aq.SMA(2), name="w5", freq="5MIN", plot=True)

    defs = _run(Probe).indicator_definitions
    assert dict(zip(defs["indicator_key"], defs["freq"]))["w5"] == "5min"


def test_record_indicator_freq_annotates_manual_points() -> None:
    """手写点也能标注周期: ``record_indicator(..., freq=...)``."""

    class Manual(Strategy):
        def on_bar(self, bar: Bar) -> None:
            self.record_indicator("manual_d", 1.0, freq="1d")

    defs = _run(Manual).indicator_definitions
    assert dict(zip(defs["indicator_key"], defs["freq"]))["manual_d"] == "1d"


def test_definition_freq_keeps_first_non_empty_value() -> None:
    """定义行的 freq 首次定下后只填空值, 与 display_name/pane 同口径."""
    recorder = IndicatorRecorder()
    stamp = pd.Timestamp("2024-01-02 15:00")
    for name, freq in (
        ("bare_then_daily", None),
        ("bare_then_daily", "1d"),
        ("daily_then_bare", "1d"),
        ("daily_then_bare", None),
    ):
        recorder.record(
            name=name,
            value=1.0,
            symbol=SYMBOL,
            timestamp=stamp,
            owner_strategy_id="_default",
            freq=freq,
        )

    # 投影回 DataFrame 也要认这份定义(否则只有 _definitions 对得上, 导出不一致)
    defs = {
        d["indicator_key"]: d["freq"] for d in recorder.build_payload()["definitions"]
    }
    assert defs["bare_then_daily"] == "1d"
    assert defs["daily_then_bare"] == "1d"


# --------------------------------------------------------------- 折叠与过滤


def test_daily_axis_collapses_intraday_points_that_is_what_filter_prevents() -> None:
    """日线时间轴上 1min 指标的整天点位塌成 1 个 —— 过滤要避免的正是它."""
    result = _run()
    segment = build_review_payload(result, _daily_market_data())["symbols"][0]
    series = {item["indicator_key"]: item for item in segment["indicators"]}

    minute_points = result.indicator_df()
    per_day = len(minute_points[minute_points["indicator_key"] == "ma_min"])
    assert per_day > len(DAYS)
    # 每天只剩最后一个值
    assert len(series["ma_min"]["points"]) == len(DAYS)
    # 日线窗口指标本来就是每天一个点
    assert len(series["ma_day"]["points"]) == len(DAYS)


@pytest.mark.parametrize(
    ("freqs", "expected"),
    [
        (None, {"ma_day", "ma_min"}),
        (("1d",), {"ma_day"}),
        ((None,), {"ma_min"}),
        (("1d", None), {"ma_day", "ma_min"}),
        (("5min",), set()),
    ],
)
def test_review_payload_filters_indicators_by_freq(
    freqs: Any, expected: set[str]
) -> None:
    """``indicator_freqs`` 指定本次只保留哪些周期口径, 默认全画(向后兼容)."""
    result = _run()
    payload = build_review_payload(result, _daily_market_data(), indicator_freqs=freqs)
    keys = {item["indicator_key"] for item in payload["symbols"][0]["indicators"]}
    assert keys == expected


def test_review_payload_indicator_filter_predicate() -> None:
    """谓词给"周期不短于图周期"这类比枚举更细的规则用."""
    result = _run()
    payload = build_review_payload(
        result,
        _daily_market_data(),
        indicator_filter=lambda definition: definition.get("freq") is not None,
    )
    keys = {item["indicator_key"] for item in payload["symbols"][0]["indicators"]}
    assert keys == {"ma_day"}


def test_review_payload_default_keeps_previous_behaviour() -> None:
    """不传过滤参数时输出与加列之前一致: 所有指标都画."""
    result = _run()
    payload = build_review_payload(result, _daily_market_data())
    keys = {item["indicator_key"] for item in payload["symbols"][0]["indicators"]}
    assert keys == {"ma_day", "ma_min"}


def test_plot_kline_review_accepts_freq_filter(tmp_path: Path) -> None:
    """公开入口 ``plot_kline_review`` 透传过滤参数."""
    from akquant.lwc import plot_kline_review

    result = _run()
    out = tmp_path / "review.html"
    path = plot_kline_review(
        result,
        _daily_market_data(),
        filename=str(out),
        indicator_freqs=("1d",),
    )
    html = Path(path).read_text(encoding="utf-8")
    # 过滤确实生效: 页面里只剩被选中的周期的指标
    assert "ma_day" in html
    assert "ma_min" not in html


# --------------------------------------------------------------- 适配层


def _def(key: str, **over: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "owner_strategy_id": "_default",
        "indicator_key": key,
        "display_name": key,
        "pane": 0,
        "render_type": "line",
        "color": None,
        "reference_lines": [],
        "freq": None,
    }
    base.update(over)
    return base


def _pt(key: str, ts_ms: int, value: float) -> Dict[str, Any]:
    return {
        "owner_strategy_id": "_default",
        "indicator_key": key,
        "symbol": SYMBOL,
        "timestamp": ts_ms * 1_000_000,
        "timestamp_ms": ts_ms,
        "value": value,
        "warmup": False,
    }


def test_lwc_series_carry_freq_and_support_freq_filter() -> None:
    """每条 series(含 candle 组)自带 ``freq``, 适配层也能按它过滤."""
    defs = [
        _def("ha.open", group="ha", role="open", render_type="candle", freq="5min"),
        _def("ha.high", group="ha", role="high", render_type="candle", freq="5min"),
        _def("ha.low", group="ha", role="low", render_type="candle", freq="5min"),
        _def("ha.close", group="ha", role="close", render_type="candle", freq="5min"),
        _def("ma"),
    ]
    points = []
    for key in ("ha.open", "ha.high", "ha.low", "ha.close", "ma"):
        points.append(_pt(key, 1_704_067_200_000, 1.0))

    series = to_lwc_indicator_series(defs, points, SYMBOL, intraday=True)
    by_key = {item["series_key"]: item for item in series}
    assert by_key["ha"]["freq"] == "5min"
    assert by_key["ha"]["series_type"] == "Candlestick"
    assert by_key["ma"]["freq"] is None

    only_window = to_lwc_indicator_series(
        defs, points, SYMBOL, intraday=True, freqs=("5min",)
    )
    assert [item["series_key"] for item in only_window] == ["ha"]
    only_base = to_lwc_indicator_series(
        defs, points, SYMBOL, intraday=True, freqs=(None,)
    )
    assert [item["series_key"] for item in only_base] == ["ma"]


def test_lwc_series_filter_keeps_series_keys_stable() -> None:
    """过滤不能让 series_key 退化: 实时流按未过滤全集算键."""
    defs = [
        _def("ema", owner_strategy_id="_default", freq="1d"),
        _def("ema", owner_strategy_id="sub"),
    ]
    points = [
        _pt("ema", 1_704_067_200_000, 1.0),
        dict(_pt("ema", 1_704_067_200_000, 2.0), owner_strategy_id="sub"),
    ]
    series = to_lwc_indicator_series(defs, points, SYMBOL, intraday=True, freqs=("1d",))
    # sub 的 ema 被过滤掉了, 键仍带 owner 前缀(与流侧一致)
    assert [item["series_key"] for item in series] == ["_default:ema"]


# --------------------------------------------------------------- 流(1.9)


def _event(event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": "run",
        "seq": 1,
        "ts": 0,
        "event_type": event_type,
        "symbol": SYMBOL,
        "level": "info",
        "payload": payload,
    }


def test_stream_point_and_snapshot_carry_freq() -> None:
    """流事件的 point 对象与 snapshot item 都带 ``freq``."""
    payloads: List[Dict[str, str]] = []
    recorder = IndicatorRecorder(
        stream_emitter=lambda event_type, symbol, level, payload: payloads.append(
            payload
        )
    )
    recorder.record(
        name="ma_day",
        value=1.0,
        symbol=SYMBOL,
        timestamp=1,
        owner_strategy_id="a",
        freq="1d",
    )
    recorder.record(
        name="ma_min",
        value=2.0,
        symbol=SYMBOL,
        timestamp=1,
        owner_strategy_id="a",
    )
    recorder.flush_stream_snapshot()

    point_day, point_min, snapshot = payloads
    assert point_day["freq"] == "1d"
    assert point_min["freq"] == ""
    point = point_day
    items = json.loads(snapshot["items_json"])
    assert {item["indicator_key"]: item["freq"] for item in items} == {
        "ma_day": "1d",
        "ma_min": "",
    }

    message = aq.to_indicator_message(_event("indicator_point", point))
    assert message is not None
    assert message["indicator"]["freq"] == "1d"
    assert message["schema_version"] == aq.STREAM_SCHEMA_VERSION

    snap_message = aq.to_indicator_message(_event("indicator_snapshot", snapshot))
    assert snap_message is not None
    assert {
        item["indicator_key"]: item["freq"]
        for item in snap_message["snapshot"]["items"]
    } == {"ma_day": "1d", "ma_min": ""}


def test_schema_version_is_at_least_1_9() -> None:
    """契约不低于 1.9(freq 自 1.9 起)."""
    major, _, minor = aq.STREAM_SCHEMA_VERSION.partition(".")
    assert (int(major), int(minor)) >= (1, 9), aq.STREAM_SCHEMA_VERSION


def test_older_events_default_freq_to_empty_string() -> None:
    """1.8 及更早的事件与旧协议 sink 没有 freq: 桥接后为空串(= 基础周期)."""
    message = aq.to_indicator_message(
        _event(
            "indicator_point",
            {"indicator_key": "ema", "value": "1.0", "timestamp": "1"},
        )
    )
    assert message is not None
    assert message["indicator"]["freq"] == ""
    snapshot = aq.to_indicator_message(
        _event(
            "indicator_snapshot",
            {
                "timestamp": "1",
                "items_json": json.dumps([{"indicator_key": "ema", "value": 1.0}]),
            },
        )
    )
    assert snapshot is not None
    assert snapshot["snapshot"]["items"][0]["freq"] == ""


def test_to_lwc_update_carries_freq() -> None:
    """增量更新也带周期, 前端不必等一次全量 payload."""
    message = aq.to_indicator_message(
        _event(
            "indicator_point",
            {
                "indicator_key": "ma_day",
                "value": "1.0",
                "timestamp": "1",
                "timestamp_ms": "1000",
                "freq": "1d",
            },
        )
    )
    assert message is not None
    update = to_lwc_update(message)
    assert update is not None
    assert update["freq"] == "1d"


# --------------------------------------------------------------- 第三方 sink


class _LegacySink:
    """1.8 及更早协议签名的 sink: ``record()`` 不接受 freq."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def record(
        self,
        *,
        name: str,
        value: Any,
        symbol: str,
        timestamp: Any,
        owner_strategy_id: str,
        display_name: Any = None,
        pane: int = 0,
        render_type: str = "line",
        unit: Any = None,
        precision: Any = None,
        color: Any = None,
        meta: Any = None,
        reference_lines: Any = None,
        scale_group: Any = None,
        warmup: bool = False,
        confirmed: bool = True,
        phase: str = "run",
        group: str = "",
        role: str = "",
    ) -> None:
        self.calls.append(name)

    def build_payload(self) -> Dict[str, List[Dict[str, Any]]]:
        return {"definitions": [], "instances": [], "points": []}

    def flush_stream_snapshot(self) -> None:
        return None

    def set_stream_emitter(self, stream_emitter: Any) -> None:
        return None


def test_legacy_sink_without_freq_keyword_still_works() -> None:
    """按 1.8 及更早协议实现的第三方 sink 不会因为新增 freq 首次记录就 TypeError."""
    sink = _LegacySink()
    _run(indicator_recorder=sink)
    assert "ma_day" in sink.calls


def test_viz_review_forwards_freq_filter(tmp_path: Path) -> None:
    """文档推荐的入口 ``result.viz.review()`` 也能按周期过滤."""
    result = _run()
    path = result.viz.review(
        _daily_market_data(),
        filename=str(tmp_path / "viz.html"),
        indicator_freqs=("1d",),
    )
    html = Path(path).read_text(encoding="utf-8")
    assert "ma_day" in html
    assert "ma_min" not in html


@pytest.mark.parametrize("bad", ["1d", b"1d"])
def test_freq_filter_rejects_bare_string(bad: Any) -> None:
    """裸字符串会被逐字符拆开 -> 静默的空图; 直接报错, 别让用户拿到一张空图."""
    result = _run()
    with pytest.raises(TypeError, match="freqs="):
        build_review_payload(result, _daily_market_data(), indicator_freqs=bad)
    with pytest.raises(TypeError, match="freqs="):
        to_lwc_indicator_series([], [], SYMBOL, True, freqs=bad)


def test_empty_freq_filter_is_allowed() -> None:
    """``()`` 是合法的"一条都不留", 与裸字符串的误用区分开."""
    result = _run()
    payload = build_review_payload(result, _daily_market_data(), indicator_freqs=())
    assert payload["symbols"][0]["indicators"] == []


# --------------------------------------------------------------- 维护者补充


def test_definition_freq_first_value_wins_and_points_follow_definition() -> None:
    """同一键先后给出不同周期: 定义保留首个非空值, 之后的点都带定义的周期."""
    payloads: List[Dict[str, str]] = []
    recorder = IndicatorRecorder(
        stream_emitter=lambda event_type, symbol, level, payload: payloads.append(
            payload
        )
    )
    for index, freq in enumerate(("1d", "5min", None)):
        recorder.record(
            name="x",
            value=1.0,
            symbol=SYMBOL,
            timestamp=(index + 1) * 60_000_000_000,
            owner_strategy_id="_default",
            freq=freq,
        )
    assert recorder.build_payload()["definitions"][0]["freq"] == "1d"
    assert [payload["freq"] for payload in payloads] == ["1d", "1d", "1d"]


def test_streaming_sink_point_and_snapshot_carry_freq() -> None:
    """实盘的流式采集器: point 与 snapshot item 同样带 ``freq``."""
    from akquant.live._stream_sink import StreamingIndicatorSink

    events: List[Any] = []
    sink = StreamingIndicatorSink(events.append)
    sink.record(
        name="ma_day",
        value=1.0,
        symbol=SYMBOL,
        timestamp=1,
        owner_strategy_id="a",
        freq="1D",
    )
    sink.record(
        name="ma_min", value=2.0, symbol=SYMBOL, timestamp=1, owner_strategy_id="a"
    )
    sink.flush_stream_snapshot()

    messages = [aq.to_indicator_message(event) for event in events]
    points = {
        message["indicator"]["indicator_key"]: message["indicator"]["freq"]
        for message in messages
        if message is not None and message["type"] == "point"
    }
    assert points == {"ma_day": "1d", "ma_min": ""}
    snapshots = [
        message
        for message in messages
        if message is not None and message["type"] == "snapshot"
    ]
    assert len(snapshots) == 1
    assert {
        item["indicator_key"]: item["freq"]
        for item in snapshots[0]["snapshot"]["items"]
    } == {"ma_day": "1d", "ma_min": ""}


def test_backtest_stream_freq_matches_definitions() -> None:
    """回测里流事件的 ``freq`` 与定义行一致(空串对应 None)."""
    events: List[Any] = []
    result = _run(on_event=events.append)
    defs = result.indicator_definitions
    expected = {
        key: (freq or "") for key, freq in zip(defs["indicator_key"], defs["freq"])
    }
    seen: Dict[str, set[str]] = {}
    for event in events:
        if not aq.is_indicator_stream_event(event):
            continue
        message = aq.to_indicator_message(event)
        if message is None or message["type"] != "point":
            continue
        point = message["indicator"]
        seen.setdefault(point["indicator_key"], set()).add(point["freq"])
    assert seen == {key: {freq} for key, freq in expected.items()}
    assert expected == {"ma_day": "1d", "ma_min": ""}


def test_definitions_fold_blank_freq_to_none() -> None:
    """外部采集器给出的空白 ``freq`` 在定义表里是 None, 列为 object."""
    result = _run()
    rows = [dict(row) for row in result.indicator_outputs["definitions"]]
    for row in rows:
        if row["indicator_key"] == "ma_min":
            row["freq"] = "  "
    result.indicator_outputs = dict(result.indicator_outputs, definitions=rows)
    result.__dict__.pop("indicator_definitions", None)
    defs = result.indicator_definitions
    assert defs["freq"].dtype == object
    assert dict(zip(defs["indicator_key"], defs["freq"]))["ma_min"] is None


def test_plain_series_carries_window_freq() -> None:
    """非 candle 的 series 也带各自的 ``freq``."""
    result = _run()
    segment = build_review_payload(result, _daily_market_data())["symbols"][0]
    assert {item["indicator_key"]: item["freq"] for item in segment["indicators"]} == {
        "ma_day": "1d",
        "ma_min": None,
    }


def test_review_entries_forward_indicator_filter(tmp_path: Path) -> None:
    """``plot_kline_review`` 与 ``result.viz.review()`` 都把谓词传到 payload."""
    from akquant.lwc import plot_kline_review

    result = _run()

    def only_base(definition: Any) -> bool:
        return definition.get("freq") is None

    for name, render in (
        ("plot", plot_kline_review),
        ("viz", lambda *args, **kwargs: result.viz.review(*args[1:], **kwargs)),
    ):
        path = render(
            result,
            _daily_market_data(),
            filename=str(tmp_path / f"{name}.html"),
            indicator_filter=only_base,
        )
        html = Path(path).read_text(encoding="utf-8")
        assert "ma_min" in html, name
        assert "ma_day" not in html, name


# ------------------------------------------- 同一键先后给不同周期: 两个采集器同口径

FREQ_SEQUENCE = (None, "1d", "5min", None)


def _point_freqs(kind: str, freqs: Any = FREQ_SEQUENCE) -> List[str]:
    """同一键依次以 ``freqs`` 上报, 返回各个点的流事件里的 ``freq``."""
    from akquant.live._stream_sink import StreamingIndicatorSink

    payloads: List[Dict[str, str]] = []
    sink: Any
    if kind == "backtest":
        sink = IndicatorRecorder(
            stream_emitter=lambda event_type, symbol, level, payload: payloads.append(
                payload
            )
        )
    else:
        sink = StreamingIndicatorSink(
            lambda event: payloads.append(dict(event["payload"]))
        )
    for index, freq in enumerate(freqs):
        sink.record(
            name="x",
            value=1.0,
            symbol=SYMBOL,
            timestamp=(index + 1) * 60_000_000_000,
            owner_strategy_id="_default",
            freq=freq,
        )
    return [payload["freq"] for payload in payloads]


def _freq_warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "周期" in record.getMessage()
    ]


@pytest.mark.parametrize("kind", ["backtest", "live"])
def test_both_sinks_keep_first_freq_and_warn_once(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    """回测与实盘采集器: 首个非空周期定下后不再变, 不同的周期只告警一次."""
    with caplog.at_level(logging.WARNING):
        freqs = _point_freqs(kind, (None, "1d", "5min", None, "5min", "1h", "1D"))
    assert freqs == ["", "1d", "1d", "1d", "1d", "1d", "1d"]
    warned = _freq_warnings(caplog)
    assert len(warned) == 1, warned
    # 写明键、已定的周期与被忽略的周期
    assert "'x'" in warned[0] and "'1d'" in warned[0] and "'5min'" in warned[0]


def test_backtest_and_live_sinks_agree_on_freq_sequence() -> None:
    """同一序列在两个采集器上发出的点逐个相同."""
    assert _point_freqs("backtest") == _point_freqs("live") == ["", "1d", "1d", "1d"]


@pytest.mark.parametrize("kind", ["backtest", "live"])
def test_consistent_freq_does_not_warn(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    """周期前后一致(含空值与大小写不同的同一标签)不告警."""
    with caplog.at_level(logging.WARNING):
        assert _point_freqs(kind, (None, "1d", None, "1D")) == ["", "1d", "1d", "1d"]
    assert not _freq_warnings(caplog)


def test_live_sink_freq_is_per_owner_and_key() -> None:
    """实盘采集器按 ``(owner, key)`` 记周期: 不同 owner 的同名键互不影响."""
    from akquant.live._stream_sink import StreamingIndicatorSink

    events: List[Any] = []
    sink = StreamingIndicatorSink(events.append)
    for owner, name, freq in (
        ("a", "x", "1d"),
        ("b", "x", None),
        ("a", "y", "5min"),
        ("a", "x", None),
        ("b", "x", None),
    ):
        sink.record(
            name=name,
            value=1.0,
            symbol=SYMBOL,
            timestamp=1,
            owner_strategy_id=owner,
            freq=freq,
        )
    seen = [
        (
            event["payload"]["owner_strategy_id"],
            event["payload"]["indicator_key"],
            event["payload"]["freq"],
        )
        for event in events
    ]
    assert seen == [
        ("a", "x", "1d"),
        ("b", "x", ""),
        ("a", "y", "5min"),
        ("a", "x", "1d"),
        ("b", "x", ""),
    ]
    sink.flush_stream_snapshot()
    snapshot = aq.to_indicator_message(events[-1])
    assert snapshot is not None and snapshot["type"] == "snapshot"


@pytest.mark.parametrize("kind", ["backtest", "live"])
def test_freq_survives_reset_series(kind: str) -> None:
    """重建标记不清掉已定的周期: 重建前后同一条线的 ``freq`` 一致."""
    from akquant.live._stream_sink import StreamingIndicatorSink

    payloads: List[Dict[str, str]] = []
    sink: Any
    if kind == "backtest":
        sink = IndicatorRecorder(
            stream_emitter=lambda event_type, symbol, level, payload: payloads.append(
                payload
            )
        )
    else:
        sink = StreamingIndicatorSink(
            lambda event: payloads.append(dict(event["payload"]))
        )

    def record(index: int, freq: Any) -> None:
        sink.record(
            name="x",
            value=1.0,
            symbol=SYMBOL,
            timestamp=(index + 1) * 60_000_000_000,
            owner_strategy_id="_default",
            freq=freq,
            phase="preload" if index == 1 else "run",
        )

    record(0, "1d")
    sink.reset_series(
        symbol=SYMBOL,
        series=[("_default", "x")],
        reason="replace_history",
        timestamp=120_000_000_000,
    )
    record(1, None)
    record(2, "1d")
    assert [payload["freq"] for payload in payloads if "freq" in payload] == [
        "1d",
        "1d",
        "1d",
    ]


def test_live_window_indicator_keeps_freq_through_preload_and_rebuild() -> None:
    """实盘: ``self.I(freq=)`` 的点在预热回放、实时与重建回放阶段都带同一周期."""
    from akquant import AssetType, Instrument, run_live

    base = pd.Timestamp("2024-01-02 10:01:00", tz="Asia/Shanghai")

    def bar(close: float, minute: int) -> Bar:
        return Bar(
            timestamp=int((base + pd.Timedelta(minutes=minute)).value),
            open=close,
            high=close + 0.5,
            low=close - 0.5,
            close=close,
            volume=1000.0,
            symbol=SYMBOL,
        )

    class Live(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.subscribe_bars("2min")

        def on_start(self) -> None:
            self.base_ma = self.I(aq.SMA(2), name="base_ma", plot=True)
            self.win_ma = self.I(aq.SMA(2), name="win_ma", freq="2min", plot=True)

        def on_bar(self, bar_: Bar) -> None:
            if int(bar_.timestamp) == int((base + pd.Timedelta(minutes=7)).value):
                self.replace_history([bar(100.0 + m, m) for m in range(8)])

    events: List[Any] = []
    run_live(
        strategy_cls=Live,
        instruments=[
            Instrument(
                symbol=SYMBOL,
                asset_type=AssetType.Stock,
                multiplier=1.0,
                margin_ratio=1.0,
                tick_size=0.01,
                lot_size=1,
                option_type=None,
                strike_price=None,
                expiry_date=None,
            )
        ],
        broker="replay",
        trading_mode="paper",
        gateway_options={
            "bars": [bar(10.0 + m, m) for m in range(12)],
            "freq": "1min",
        },
        cash=1_000_000.0,
        show_progress=False,
        duration="60s",
        on_event=events.append,
        preload_history=[bar(5.0 + m, m - 10) for m in range(10)],
    )
    messages = aq.to_indicator_messages(events)
    # 三段: 启动时的预热回放 -> 实时 -> 重建标记之后的回放与实时
    seen: Dict[str, Dict[tuple[str, str], set[str]]] = {}
    stage = "before_reset"
    for message in messages:
        if message["type"] == "reset":
            stage = "after_reset"
        if message["type"] != "point":
            continue
        point = message["indicator"]
        seen.setdefault(point["indicator_key"], {}).setdefault(
            (stage, point["phase"]), set()
        ).add(point["freq"])
    stages = {
        ("before_reset", "preload"),
        ("before_reset", "run"),
        ("after_reset", "preload"),
        ("after_reset", "run"),
    }
    assert seen["win_ma"] == {key: {"2min"} for key in stages}
    assert seen["base_ma"] == {key: {""} for key in stages}


def test_declared_indicator_freq_is_untouched_by_first_freq_rule(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``self.I(freq=)`` 声明的指标不受影响: 周期照旧, 也不告警."""
    with caplog.at_level(logging.WARNING):
        defs = _run().indicator_definitions
    assert dict(zip(defs["indicator_key"], defs["freq"])) == {
        "ma_day": "1d",
        "ma_min": None,
    }
    assert not _freq_warnings(caplog)
