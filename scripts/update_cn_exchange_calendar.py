"""重新生成内置的中国交易所休市日表 ``src/calendar/cn_exchange_closed.txt``.

数据取自 AKShare ``calendar_trade_date_hist_sina()``(上交所交易日历)。文件只存
"覆盖范围内休市的工作日": 周末从不开市, 其余工作日都是交易日。

每年年底交易所公布下一年休市安排后运行一次, 然后 ``uvx maturin develop``
重新编译并跑 ``tests/test_builtin_calendar.py``::

    uv run --no-sync python scripts/update_cn_exchange_calendar.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TARGET = (
    Path(__file__).resolve().parents[1] / "src" / "calendar" / "cn_exchange_closed.txt"
)

HEADER = """\
# 中国交易所(沪深及期货交易所)休市的工作日。
# 由 scripts/update_cn_exchange_calendar.py 生成。
# 覆盖范围内: 周末不开市; 周一至周五中, 本表列出的日期休市, 其余都是交易日。
# 覆盖范围之外按"周一至周五"推算。请勿手工编辑。
"""

#: 交易所已公布休市安排、但交易日历数据源(新浪)尚未纳入的年度工作日。
#: 来源:《国务院办公厅关于2027年部分节假日安排的通知》(2026-11-05)。
#: 调休上班的周末不是交易日, 不在此列。数据源覆盖到该年后删除对应年度。
KNOWN_CLOSED: dict[str, tuple[str, ...]] = {
    "2027": (
        "2027-01-01",
        "2027-02-05",
        "2027-02-08",
        "2027-02-09",
        "2027-02-10",
        "2027-02-11",
        "2027-02-12",
        "2027-04-05",
        "2027-05-03",
        "2027-05-04",
        "2027-05-05",
        "2027-06-09",
        "2027-09-15",
        "2027-10-01",
        "2027-10-04",
        "2027-10-05",
        "2027-10-06",
        "2027-10-07",
    ),
}


def main() -> int:
    """抓取交易日历并写出休市日表."""
    import akshare as ak

    trade = pd.DatetimeIndex(
        pd.to_datetime(ak.calendar_trade_date_hist_sina()["trade_date"])
    )
    trade = trade.sort_values().unique()
    if len(trade) < 8000:
        print(f"交易日数量异常: {len(trade)}", file=sys.stderr)
        return 1
    weekend = trade[trade.weekday >= 5]
    if len(weekend):
        # 文件格式假定周末从不开市; 出现周末交易日时需要先扩展格式
        print(f"出现周末交易日, 当前格式无法表示: {list(weekend[:5])}", file=sys.stderr)
        return 1
    if KNOWN_CLOSED:
        known = pd.DatetimeIndex(
            sorted(
                {pd.Timestamp(day) for days in KNOWN_CLOSED.values() for day in days}
            )
        )
        weekend = known[known.weekday >= 5]
        if len(weekend):
            print(f"休市安排落在周末: {list(weekend[:5])}", file=sys.stderr)
            return 1
        conflict = known.intersection(trade)
        if len(conflict):
            print(
                f"休市安排与数据源冲突(数据源视为交易日): {list(conflict[:5])}",
                file=sys.stderr,
            )
            return 1
    else:
        known = pd.DatetimeIndex([])
    first, last_traded = trade[0], trade[-1]
    # 数据源范围内: 工作日减去交易日。范围之外数据源没有数据, 只能补已公布的休市日,
    # 其余工作日按开市(与运行时的推算口径一致)。
    closed = pd.bdate_range(first, last_traded).difference(trade)
    last = last_traded
    if KNOWN_CLOSED:
        last = max(last, pd.Timestamp(f"{max(KNOWN_CLOSED)}-12-31"))
        closed = closed.union(known[(known > last_traded) & (known <= last)])
    closed = closed[(closed >= first) & (closed <= last)]
    lines = [HEADER.rstrip("\n"), f"coverage {first.date()} {last.date()}"]
    lines.extend(str(day.date()) for day in closed)
    TARGET.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    span = f"{first.date()} ~ {last.date()}"
    print(f"{TARGET.name}: 覆盖 {span}, 休市工作日 {len(closed)} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
