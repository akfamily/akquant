"""openctp-ctp 导入与未安装时的占位类.

安装了 ``openctp-ctp`` 时导入 ``mdapi`` / ``tdapi`` 并置 ``HAS_OPENCTP = True``;
未安装时把两者替换为占位类并置 ``HAS_OPENCTP = False``, 使模块本身可以正常导入,
网关在构造时据此抛出 ImportError。
"""

try:
    from openctp_ctp import thostmduserapi as mdapi  # type: ignore
    from openctp_ctp import thosttraderapi as tdapi  # type: ignore

    HAS_OPENCTP = True
except ImportError:
    HAS_OPENCTP = False

    class MockSpi:
        """Mock SPI class for when openctp-ctp is not installed."""

        pass

    class MockMdApi:
        """Mock market API namespace."""

        CThostFtdcMdSpi = MockSpi

    class MockTdApi:
        """Mock trader API namespace."""

        CThostFtdcTraderSpi = MockSpi

    mdapi = MockMdApi  # type: ignore
    tdapi = MockTdApi  # type: ignore
