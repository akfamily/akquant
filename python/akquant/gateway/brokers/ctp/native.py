# -*- coding: utf-8 -*-
"""
CTP Gateway Implementation for AKQuant.

This module provides CTP (China Futures) connectivity using openctp-ctp library.
"""

from ....log import get_logger
from ._ctp_api import HAS_OPENCTP, mdapi, tdapi
from ._ctp_market import CTPMarketGateway, _book_side
from ._ctp_trader import CTPTraderGateway
from ._ctp_trader_queries import QUERY_FLOW_CONTROL_CODES, QUERY_MAX_ATTEMPTS

logger = get_logger("gateway.ctp_native")


__all__ = [
    "CTPMarketGateway",
    "CTPTraderGateway",
    "HAS_OPENCTP",
    "QUERY_FLOW_CONTROL_CODES",
    "QUERY_MAX_ATTEMPTS",
    "_book_side",
    "logger",
    "mdapi",
    "tdapi",
]
