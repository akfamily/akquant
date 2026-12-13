"""polars 是选装依赖：缺包时 akquant 主包照常导入，akquant.factor 给出安装提示."""

import os
import subprocess
import sys
import textwrap

import pytest

_BLOCK_POLARS = """
import sys

class _BlockPolars:
    \"\"\"模拟未安装 polars：找到 polars 即抛 ImportError.\"\"\"

    def find_spec(self, name, path=None, target=None):
        if name == "polars" or name.startswith("polars."):
            raise ImportError("No module named 'polars' (simulated)")
        return None

sys.meta_path.insert(0, _BlockPolars())
"""


def _run(body: str) -> subprocess.CompletedProcess:
    code = _BLOCK_POLARS + textwrap.dedent(body)
    # 子进程的报错含中文：固定用 UTF-8 输出并按 UTF-8 解码。否则 Windows 上父进程按系统
    # 编码解码失败，stderr 会变成 None，断言拿不到内容。
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
    )


def test_core_import_does_not_require_polars() -> None:
    """Import akquant 不导入 polars，缺包时照常可用."""
    result = _run(
        """
        import akquant
        assert "polars" not in sys.modules, "import akquant 不应导入 polars"
        print("ok")
        """
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_factor_import_explains_how_to_install_polars() -> None:
    """Import akquant.factor 缺包时报错并提示安装 akquant[factor]."""
    result = _run(
        """
        import akquant.factor  # noqa: F401
        """
    )
    assert result.returncode != 0
    assert "akquant[factor]" in result.stderr
    assert "ImportError" in result.stderr


def test_factor_import_works_when_polars_present() -> None:
    """装了 polars 时 akquant.factor 正常导入."""
    pytest.importorskip("polars")
    import akquant.factor

    assert hasattr(akquant.factor, "FactorEngine")
    assert hasattr(akquant.factor, "ExpressionParser")
