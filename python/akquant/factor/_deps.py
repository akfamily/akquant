"""`akquant.factor` 的选装依赖 polars.

polars 只被因子表达式引擎使用，已从必装依赖移到 ``akquant[factor]``。
缺包时在这里给出安装提示，避免用户只看到裸的 ``ModuleNotFoundError``。
"""

POLARS_HINT = (
    "akquant.factor 需要 polars。请安装选装依赖："
    'pip install "akquant[factor]"（或单独 pip install polars）'
)

try:
    import polars as pl
except ImportError as exc:  # pragma: no cover - 缺包路径有专门测试
    raise ImportError(POLARS_HINT) from exc

__all__ = ["POLARS_HINT", "pl"]
