"""akquant.live 公开 API 与版本号回归."""


def test_streaming_indicator_sink_is_public() -> None:
    """StreamingIndicatorSink 可从 akquant.live 直接导入."""
    from akquant.live import StreamingIndicatorSink
    from akquant.live._stream_sink import StreamingIndicatorSink as Private

    assert StreamingIndicatorSink is Private


def test_engine_rule_version_is_current() -> None:
    """规则版本为 2.8.1(全局 ticks 滑点按各标的 tick_size 换算; 卖出滑点价下限 1 跳)."""
    import akquant

    assert akquant.__engine_rule_version__ == "2.8.1"
