import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("tomllib", reason="check_release.py 需要 Python 3.11+")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_release.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_release", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_release"] = module
    spec.loader.exec_module(module)
    return module


check_release = _load_script()

CHANGELOG = """# Changelog

## [Unreleased]

## [1.2.3] - 2026-10-28

### Fixed
- 修了一个问题。

## [1.2.2] - 2026-10-01

- 更早的条目。
"""


SERVER_NAME = "io.github.akfamily/akquant"


def _server_json(server: str, package: str, with_spec: str) -> str:
    return json.dumps(
        {
            "name": SERVER_NAME,
            "version": server,
            "packages": [
                {
                    "registryType": "pypi",
                    "identifier": "akquant",
                    "version": package,
                    "runtimeHint": "uvx",
                    "runtimeArguments": [
                        {"type": "named", "name": "--with", "value": with_spec}
                    ],
                }
            ],
        }
    )


def _make_repo(
    root: Path,
    *,
    pyproject: str = "1.2.3",
    cargo: str = "1.2.3",
    lock: str = "1.2.3",
    changelog: str = CHANGELOG,
    server: str = "1.2.3",
    server_package: str = "1.2.3",
    server_with: str = "akquant[mcp]==1.2.3",
    readme: str = f"# AKQuant\n\n<!-- mcp-name: {SERVER_NAME} -->\n",
) -> Path:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "akquant"\nversion = "{pyproject}"\n', encoding="utf-8"
    )
    (root / "Cargo.toml").write_text(
        f'[package]\nname = "akquant"\nversion = "{cargo}"\n', encoding="utf-8"
    )
    (root / "Cargo.lock").write_text(
        "version = 4\n\n"
        '[[package]]\nname = "polars"\nversion = "0.55.2"\n\n'
        f'[[package]]\nname = "akquant"\nversion = "{lock}"\n',
        encoding="utf-8",
    )
    (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    (root / "server.json").write_text(
        _server_json(server, server_package, server_with), encoding="utf-8"
    )
    (root / "README.md").write_text(readme, encoding="utf-8")
    return root


def _run(root: Path, *args: str) -> int:
    return int(check_release.main([*args, "--root", str(root)]))


def test_consistent_versions_pass_with_and_without_tag(tmp_path: Path) -> None:
    """各处版本一致时，带不带 tag 都通过."""
    root = _make_repo(tmp_path)
    assert _run(root) == 0
    assert _run(root, "v1.2.3") == 0


@pytest.mark.parametrize(
    ("field", "label"),
    [("pyproject", "pyproject.toml"), ("cargo", "Cargo.toml"), ("lock", "Cargo.lock")],
)
def test_any_drifted_source_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], field: str, label: str
) -> None:
    """任一处版本漂移都失败，并指出是哪一处."""
    root = _make_repo(tmp_path, **{field: "1.2.4"})
    assert _run(root, "v1.2.3") == 1
    assert label in capsys.readouterr().out


@pytest.mark.parametrize(
    "overrides",
    [
        {"server": "1.2.4"},
        {"server_package": "1.2.4"},
        # MCP 注册表客户端按 --with 装依赖, 版本也必须跟着走
        {"server_with": "akquant[mcp]==1.2.4"},
    ],
)
def test_server_json_version_drift_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], overrides: dict[str, str]
) -> None:
    """MCP 注册表按 server.json 登记, 其中三处版本号都必须与 tag 一致."""
    root = _make_repo(tmp_path, **overrides)
    assert _run(root, "v1.2.3") == 1
    assert "server.json" in capsys.readouterr().out


def test_server_json_with_spec_must_pin_mcp_extra(tmp_path: Path) -> None:
    """--with 必须是 akquant[mcp]==版本, 写成别的形式时报错而非静默通过."""
    root = _make_repo(tmp_path, server_with="mcp>=2.3")
    with pytest.raises(ValueError, match="--with"):
        _run(root)


def test_readme_must_carry_mcp_name_marker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """注册表靠 PyPI 项目说明里的 mcp-name 标记确认包归属, 名称须与 server.json 一致."""
    root = _make_repo(
        tmp_path, readme="# AKQuant\n\n<!-- mcp-name: io.github.someone/akquant -->\n"
    )
    assert _run(root, "v1.2.3") == 1
    assert "mcp-name" in capsys.readouterr().out


def test_lock_without_package_entry_raises(tmp_path: Path) -> None:
    """Cargo.lock 里没有 akquant 条目时报错而非静默通过."""
    root = _make_repo(tmp_path)
    (root / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "polars"\nversion = "0.55.2"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Cargo.lock"):
        _run(root)


def test_tag_not_matching_declared_version_fails(tmp_path: Path) -> None:
    """仓库内版本与 tag 不一致时失败."""
    root = _make_repo(tmp_path)
    assert _run(root, "v1.2.4") == 1


@pytest.mark.parametrize("tag", ["1.2.3", "v1.2", "v1.2.3rc1", "release-v1.2.3"])
def test_malformed_tag_fails(tmp_path: Path, tag: str) -> None:
    """非 vX.Y.Z 格式的 tag 被拒."""
    root = _make_repo(tmp_path)
    assert _run(root, tag) == 1


def test_missing_changelog_entry_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CHANGELOG 没有该版本条目时失败."""
    root = _make_repo(tmp_path, changelog="# Changelog\n\n## [1.2.2] - 2026-10-01\n")
    assert _run(root, "v1.2.3") == 1
    assert "CHANGELOG.md" in capsys.readouterr().out


def test_notes_out_writes_only_that_version_section(tmp_path: Path) -> None:
    """Release 正文只取该版本段落，不含标题和相邻版本."""
    root = _make_repo(tmp_path)
    notes = tmp_path / "notes.md"
    assert _run(root, "v1.2.3", "--notes-out", str(notes)) == 0
    assert notes.read_text(encoding="utf-8") == "### Fixed\n- 修了一个问题。\n"


def test_dist_with_matching_artifacts_passes(tmp_path: Path) -> None:
    """产物文件名都带正确版本且 wheel、sdist 齐全时通过."""
    root = _make_repo(tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in [
        "akquant-1.2.3-cp310-abi3-win_amd64.whl",
        "akquant-1.2.3-cp310-abi3-macosx_11_0_arm64.whl",
        "akquant-1.2.3.tar.gz",
    ]:
        (dist / name).touch()
    assert _run(root, "v1.2.3", "--dist", str(dist)) == 0


@pytest.mark.parametrize(
    "names",
    [
        # 产物版本与 tag 不一致
        ["akquant-1.2.2-cp310-abi3-win_amd64.whl", "akquant-1.2.3.tar.gz"],
        # 缺 sdist
        ["akquant-1.2.3-cp310-abi3-win_amd64.whl"],
        # 缺 wheel
        ["akquant-1.2.3.tar.gz"],
        # 混入无关文件
        [
            "akquant-1.2.3-cp310-abi3-win_amd64.whl",
            "akquant-1.2.3.tar.gz",
            "other-1.2.3.tar.gz",
        ],
    ],
)
def test_dist_with_bad_artifacts_fails(tmp_path: Path, names: list[str]) -> None:
    """产物版本错、缺 wheel/sdist 或混入无关文件时失败."""
    root = _make_repo(tmp_path)
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in names:
        (dist / name).touch()
    assert _run(root, "v1.2.3", "--dist", str(dist)) == 1


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _make_git_repo(root: Path) -> Path:
    """建一个临时 git 仓库: dev 比 main 多一个尚未合入的发版提交, 停在 dev."""
    _make_repo(root)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "checkout", "-q", "-b", "dev")
    (root / "note.txt").write_text("release\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "release")
    return root


requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="需要 git")


@requires_git
def test_tag_on_commit_not_merged_into_main_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """发版提交还没合入 main 就打 tag 时失败, 不进入构建.

    0.4.31、0.4.32 就是在 dev 上直接打的 tag: 发布成功, 但 main 落后两个版本,
    文档站没部署、main 上的测试也没跑。
    """
    root = _make_git_repo(tmp_path)
    assert _run(root, "v1.2.3", "--require-merged-into", "main") == 1
    assert "main" in capsys.readouterr().out


@requires_git
def test_tag_on_commit_merged_into_main_passes(tmp_path: Path) -> None:
    """合入 main 之后同一个提交通过(已打的 tag 重跑即可, 不必换版本号)."""
    root = _make_git_repo(tmp_path)
    _git(root, "checkout", "-q", "main")
    _git(root, "merge", "-q", "--no-ff", "-m", "merge dev", "dev")
    assert _run(root, "v1.2.3", "--require-merged-into", "main") == 0
    _git(root, "checkout", "-q", "dev")
    assert _run(root, "v1.2.3", "--require-merged-into", "main") == 0


@requires_git
def test_unknown_branch_ref_fails_instead_of_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """目标分支不存在(没 fetch 到)时报错, 不能当成校验通过."""
    root = _make_git_repo(tmp_path)
    assert _run(root, "v1.2.3", "--require-merged-into", "origin/main") == 1
    assert "origin/main" in capsys.readouterr().out


def test_real_repo_is_consistent() -> None:
    """仓库当前的版本声明本身自洽."""
    assert check_release.main([]) == 0
