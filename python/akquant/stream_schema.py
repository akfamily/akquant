"""Single source of truth for the frontend stream message schema version.

Both stream bridges (:mod:`akquant.indicator_stream` and
:mod:`akquant.trade_stream`, plus :mod:`akquant.user_stream` for strategy
notifications) stamp every message envelope with ``schema_version`` so a
frontend can negotiate or gracefully degrade when the contract evolves. The
version follows ``MAJOR.MINOR``:

- **MAJOR** bumps on breaking envelope/payload changes (fields removed or
  re-typed); a consumer built for an older major should refuse or downgrade.
- **MINOR** bumps on backward-compatible additions (new optional fields); an
  older consumer can safely ignore what it does not recognize.

History:
- ``1.0`` — initial versioned envelope. Shared keys: ``channel``, ``type``,
  ``run_id``, ``seq``, ``ts``, ``symbol``, ``level``, ``schema_version``.
- ``1.1`` — added ``fill.position_effect`` to the trade channel (backward
  compatible; older consumers can ignore the new field).
- ``1.2`` — added ``timestamp_ms`` to the indicator channel's ``indicator``
  (point) and ``snapshot`` objects, so the stream exit agrees with
  ``indicator_df()`` / ``export_indicators()`` on the field (backward
  compatible; older consumers can keep reading the nanosecond ``timestamp``).
- ``1.3`` — added ``confirmed`` to the indicator channel's ``indicator``
  (point) and ``snapshot`` objects. It is currently always ``True``: every
  indicator is computed after its bar closes. It exists now so that live
  intrabar indicators can later emit provisional points with ``False``
  without a MAJOR bump — a frontend that hardcodes "field absent means
  always confirmed" would make that addition breaking. Consumers should
  treat a later point with the same ``(indicator_key, symbol, timestamp)``
  as superseding an earlier one.
- ``1.4`` — added ``phase`` to the indicator channel's ``indicator`` (point)
  and ``snapshot`` objects (and to each snapshot item). ``"preload"`` marks
  points replayed from ``run_live(preload_history=)`` before the first live
  bar; ``"run"`` marks everything else (all backtest points, all live points
  after the preload). A snapshot is ``"preload"`` only when every item is.
  Absent means ``"run"``. The preload and live segments are produced by the
  same indicator instances, so a frontend can draw them as one continuous
  series and just style or filter on ``phase``.
- ``1.5`` — added ``series_key`` to the indicator channel's ``indicator``
  (point) object, and ``owner_strategy_id`` + ``series_key`` to each snapshot
  item; the snapshot gained ``series_keys`` (parallel to ``indicator_keys``),
  and its ``items_by_key`` / ``value_by_key`` are now keyed by ``series_key``.
  ``series_key`` follows the same rule as the historical
  ``akquant.indicator_identity.series_keys``: the plain ``indicator_key`` when
  only one owner uses it in the session, ``"{owner}:{key}"`` otherwise — so two
  owners (e.g. the main strategy and an ``aq.Indicator`` script) sharing a key
  no longer collapse into one line or overwrite each other. Absent (1.4
  events) means ``indicator_key``. When a second owner starts using a key
  mid-run, the switch to prefixed names happens from that message on; earlier
  points are not rewritten. Single-owner sessions see no value changes. The
  supersede rule from ``1.3`` is scoped by owner:
  ``(owner_strategy_id, indicator_key, symbol, timestamp)``.
- ``1.6`` — added ``group`` and ``role`` to the indicator channel's
  ``indicator`` (point) object and to each snapshot item, and the new
  ``render_type`` value ``"candle"``. A candle indicator
  (``Strategy.I(outputs=("open","high","low","close"), render_type="candle")``)
  still emits one single-value point per component (``indicator_key`` like
  ``ha.open``); ``group`` is the declaration name (``ha``) and ``role`` is the
  component (``open``/``high``/``low``/``close``), so a frontend can merge the
  four points of one ``(owner_strategy_id, group, symbol, timestamp)`` into a
  bar. Both fields are ``""`` for every other render type, and absent
  (1.5 events) means ``""``.
- ``1.7`` — added the indicator-channel message ``type="drawing"`` for strategy
  drawing objects (``Strategy.draw``: line/box/label/polyline/fib/table). It is
  produced by the new :func:`akquant.to_drawing_message` /
  :func:`akquant.is_drawing_stream_event` pair; ``is_indicator_stream_event`` /
  ``to_indicator_message`` deliberately do **not** match it, so consumers built
  for 1.6 never see it. Each message carries ``op`` (``"upsert"``/``"delete"``)
  and ``drawing``; identity is ``(owner_strategy_id, symbol, drawing_id)`` and a
  later upsert fully replaces an earlier one. ``symbol`` in the envelope is
  ``None`` for global tables (``drawing.symbol == "*"``).
- ``1.8`` — added the indicator-channel message ``type="reset"``, emitted by
  ``Strategy.replace_history`` (live sessions) once per replaced symbol, right
  before the rebuilt points are replayed with ``phase="preload"``. It tells the
  consumer that every point previously sent for that ``symbol`` on the listed
  series is void (the history was replaced, e.g. re-adjusted after a dividend).
  Fields next to the shared envelope: ``reason`` (``"replace_history"`` for a
  call from strategy code, ``"history_refresh"`` when the replacement comes
  from ``run_live(history_refresh="pre_open")`` — same message otherwise),
  ``series_keys`` (the affected ``series_key`` values, same naming rule as the
  points) and ``series`` (one ``{owner_strategy_id, indicator_key,
  series_key}`` per entry, parallel to ``series_keys``). It flows through
  ``is_indicator_stream_event`` / ``to_indicator_message``; a consumer built
  for 1.7 should ignore the unknown ``type`` — it then keeps the stale points
  for timestamps the new history no longer covers, and for the rest the
  supersede rule from ``1.3`` already replaces them with the replayed points.
- ``1.9`` — added ``freq`` to the indicator channel's ``indicator`` (point) object and
  to each snapshot item: the window period driving the indicator. ``""`` (absent)
  means the indicator is driven by the base feed interval; otherwise it is the
  ``subscribe_bars`` label the ``Strategy.I(freq=...)`` declaration carried (``"1d"``,
  ``"5min"``, ...). It mirrors the new nullable ``freq`` column of
  ``result.indicator_definitions``, so one run can feed both review pages: the
  base-period indicators on a minute chart, the ``freq="1d"`` ones on a daily
  chart, instead of letting a daily time axis collapse every intraday point of
  a day onto that day's last value. Backward compatible: consumers built for
  1.8 can ignore the field and keep drawing every series.
- ``1.10`` — added the optional ``offset`` field to each point of the
  indicator-channel ``type="drawing"`` object: a signed bar offset relative to
  the point's anchor bar (``ts``). Positive values are in the future and may
  extend past the last bar, so a strategy can plot forecast values to the right
  of the last candle. It is always an ``int`` in ``[-10000, 10000]``
  (``MAX_POINT_OFFSET``; a ``bool`` is rejected even though Python treats it as
  an int subclass), written only when non-zero. Absent means ``0`` (the point
  sits on the anchor bar), so consumers built for 1.9 keep their current
  behavior.
- ``1.11`` — the ``pane`` field of the indicator-channel ``type="drawing"``
  object may now be ``>= 1`` (it was always ``0`` before). Same meaning as the
  indicator ``pane``: ``0`` is the main chart, ``1..MAX_SUB_PANES`` is a sub
  pane number **local to the owner** (``owner_strategy_id``), so the object
  belongs to the sub pane that holds the indicator series of the same owner
  with the same declared ``pane``. On a sub pane the points' ``price`` is a
  value on that pane's scale, not an instrument price. ``Strategy.draw.*``
  takes ``pane=``; when omitted it follows the ``Strategy.I`` default
  (an ``aq.Indicator`` script with ``overlay=False`` draws on its own sub pane
  ``1``, everything else on ``0``). ``kind="table"`` stays on ``0``. A consumer
  that finds no indicator series on the target sub pane should skip the
  object rather than open an empty pane; consumers built for 1.10 should
  ignore objects whose ``pane`` is not ``0``.
- ``1.12`` — added ``color`` to the indicator channel's ``indicator`` (point) object
  and to each snapshot item: the color declared by ``Strategy.I(color=...)`` /
  ``record_indicator(color=...)``, the same value as the ``color`` column of
  ``result.indicator_definitions``. ``""`` (absent) means no color was declared and
  the consumer picks its own default. The four components of a ``candle``
  indicator carry the same color, meaning the whole candle is drawn in that one
  color (not the theme's up/down colors). Before 1.12 the declared color only
  reached the batch definitions, so a consumer building its chart from the stream
  alone (live sessions) never saw it. Backward compatible: consumers built for
  1.11 can ignore the field.
- ``1.13`` — added ``confirmed`` to strategy drawings (the indicator-channel
  ``type="drawing"`` object, ``upsert`` only). ``false`` marks a provisional object
  drawn on the forming (unclosed) bar from ``Strategy.on_forming_bar``: the
  framework removes or restores it at the next frame / bar close. Consumers must
  not persist a ``confirmed=false`` drawing as history. Absent means ``true``.
  Backward compatible: consumers built for 1.12 can ignore the field.
- ``1.14`` — added the user-message channel message ``type="event"`` produced by
  :func:`akquant.to_user_message` / :func:`akquant.is_user_stream_event` from
  ``Strategy.notify``. Fields: ``message.key`` / ``message.text`` /
  ``message.data`` / ``message.owner_strategy_id`` / ``message.timestamp_ms``.
  Backward compatible: consumers built for 1.13 ignore the unknown type.
"""

from typing import Any, Optional

STREAM_SCHEMA_VERSION = "1.14"


def normalize_stream_symbol(value: Any) -> Optional[str]:
    """把流事件里的标的归一成 ``str``, 未知或空值返回 ``None``.

    三个流桥(指标/交易/用户消息)共用同一口径: ``None``、空串与引擎占位符
    ``"_unknown"`` 视为无标的, 其余按 ``str(value)`` 原样返回。
    """
    if value in (None, "", "_unknown"):
        return None
    return str(value)
