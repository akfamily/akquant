# MCP Server: Let AI Assistants Write Strategies That Run

AKQuant ships a local MCP (Model Context Protocol) server. Once connected to WorkBuddy, DeepSeek Harness, Codex, Cursor, Claude or another AI assistant, the assistant can look up the API of the AKQuant version installed on your machine, statically check strategies, prepare data, run backtests, and read structured results and errors — closing the write–run–fix loop.

AKQuant is listed in the [official MCP Registry](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.akfamily/akquant) as `io.github.akfamily/akquant`; clients that install from the registry can search for it and add it directly.

## What you can ask {: #examples }

- "Using Ping An Bank (000001) daily bars for the last three years, run a 5/20-day moving-average crossover and report return, max drawdown and trade count"
- "Check `strategies/my_strategy.py` for mistakes, then run it on synthetic data"
- "Only open positions when the moving average is rising, run it again and compare with the previous run"
- "What were trades 10 to 20 in that backtest?"

To let the assistant fetch data, write the strategy and backtest it on its own, also connect AKShare's official MCP server — see [Using with AKTools](#aktools). The fastest way to connect is to tell the assistant "install the official MCP servers of AKShare and AKQuant", see [One-sentence install](#one-sentence).

## One-sentence install {: #one-sentence }

AI assistants that can edit their own configuration — WorkBuddy, DeepSeek Harness, Codex, Claude Code and others — can set everything up from one sentence:

> Install the official MCP servers of AKShare and AKQuant

The assistant writes the configuration for both servers. To have it carry on, say more:

> Install the official MCP servers of AKShare and AKQuant, use /path/to/akquant-demo as the project directory, run an example strategy and report the results

Notes:

- [Install uv](https://docs.astral.sh/uv/getting-started/installation/) first; both servers are started with `uvx`.
- Name the project directory (AKQuant's `--root`); strategy and data files go inside it. If you don't, the assistant picks one — check where.
- Most assistants need a restart or an MCP reload before the new tools appear; the first start downloads dependencies and can take a few minutes, see [Slow first start](#first-start).
- If the assistant can't do it, or your client needs manual configuration (Cursor, Claude Desktop), configure it manually as below.

## Manual configuration {: #clients }

We recommend starting it with [uv](https://docs.astral.sh/uv/)'s `uvx`: it downloads AKQuant and runs it in an isolated environment, so **you don't need to install AKQuant or start a server first**. [Install uv](https://docs.astral.sh/uv/getting-started/installation/), then create a project directory (`/path/to/akquant-demo` below); strategy and data files must live inside it.

=== "WorkBuddy"

    The easiest way is to tell WorkBuddy "install AKQuant's official MCP, with /path/to/akquant-demo as the project directory"; it configures itself.

    To add it manually, paste the configuration below into WorkBuddy's connector (MCP) settings, or edit `.workbuddy/mcp.json` in your home directory (`~/.workbuddy/mcp.json` on macOS and Linux, `%USERPROFILE%\.workbuddy\mcp.json` on Windows):

    ```json
    {
      "mcpServers": {
        "akquant": {
          "command": "uvx",
          "args": ["--from", "akquant[mcp]", "akquant-mcp", "--root", "/path/to/akquant-demo"]
        }
      }
    }
    ```

    A green dot on the connector means it is connected. To use it in one project only, put the configuration in `.workbuddy/mcp.json` inside that project. In mainland China, add `"env": {"UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple/"}` to use a mirror.

=== "DeepSeek Harness"

    The easiest way is to tell DeepSeek Harness "install the official MCP servers of AKShare and AKQuant, with /path/to/akquant-demo as the project directory". The manual configuration below also lets you check what it wrote.

    DeepSeek Harness (`dsh`) does not read `mcp.json`. MCP servers go into the profile's `cordis.patch.yml`, one `@deepseek-ai/dsh-mcp-client` plugin row per server. Edit `~/.dsh/profiles/web/cordis.patch.yml` (`%USERPROFILE%\.dsh\profiles\web\cordis.patch.yml` on Windows; use `~/.dsh/cordis.patch.yml` to apply to every profile) and append:

    ```yaml
    - insert:
        - id: mcp-akquant
          name: '@deepseek-ai/dsh-mcp-client'
          config:
            serverName: akquant
            transport: stdio
            command: uvx
            args: ['--from', 'akquant[mcp]', 'akquant-mcp', '--root', '/path/to/akquant-demo']
    ```

    - The file may already hold other patches: **append, don't overwrite**. `serverName` must be unique across all MCP servers; tools show up as e.g. `mcp__akquant__run_backtest`.
    - dsh reconnects MCP servers after you save; if nothing changes, restart `dsh web`. `dsh --profile web --dump-config` shows whether the `mcp-akquant` row is in the config.
    - dsh launches `command` without a shell; if it can't find `uvx`, use the full path of `uvx` (`where uvx` on Windows, `which uvx` on macOS and Linux).
    - The first start downloads dependencies, so the tools may take a while to appear; see [Slow first start](#first-start). In mainland China, add an `env:` map with `UV_INDEX_URL: https://mirrors.aliyun.com/pypi/simple/`.

=== "Codex"

    Tell Codex "install the official MCP servers of AKShare and AKQuant", or run:

    ```bash
    codex mcp add akquant -- uvx --from "akquant[mcp]" akquant-mcp --root /path/to/akquant-demo
    ```

    The first start downloads dependencies; you can add `startup_timeout_sec = 120` under `[mcp_servers.akquant]` in `~/.codex/config.toml` to wait longer, see [Slow first start](#first-start).

=== "Cursor"

    Add the configuration below to the project's `.cursor/mcp.json`, or the global `~/.cursor/mcp.json`:

    ```json
    {
      "mcpServers": {
        "akquant": {
          "command": "uvx",
          "args": ["--from", "akquant[mcp]", "akquant-mcp", "--root", "/path/to/akquant-demo"]
        }
      }
    }
    ```

=== "Claude Code"

    Tell Claude Code "install the official MCP servers of AKShare and AKQuant", or run in the project directory:

    ```bash
    claude mcp add akquant -- uvx --from "akquant[mcp]" akquant-mcp --root /path/to/akquant-demo
    ```

=== "Claude Desktop"

    Edit `claude_desktop_config.json` (in `~/Library/Application Support/Claude/` on macOS, `%APPDATA%\Claude\` on Windows), add the same `mcpServers` configuration as for Cursor, and restart Claude Desktop.

Notes:

- **Replace `--root` with your own directory**, e.g. `/Users/<you>/akquant-demo` on macOS. In JSON, write Windows paths with forward slashes or escape `\` as `\\`. Without `--root` the server uses the directory the client starts it in, which differs between clients, so always pass it.
- **If AKQuant is already installed with pip** (`pip install "akquant[mcp]"`), you can replace `uvx --from "akquant[mcp]" akquant-mcp` with `akquant-mcp`; it must be on PATH, or use the absolute path of the executable inside your uv/venv environment.
- **Desktop apps can't find `uvx`** (e.g. `spawn uvx ENOENT`): Claude Desktop, Cursor and similar apps may not see your shell's PATH; replace `"command": "uvx"` with the full path of `uvx` (`where uvx` on Windows, `which uvx` on macOS and Linux).
- `akquant[mcp]` includes only the MCP SDK, not AKShare: the AKQuant MCP server does not fetch data from the network. Real market data is fetched and saved to a file by AKTools, see [How data gets from AKTools to AKQuant](#aktools-handoff).

### Slow first start {: #first-start }

On first start `uvx` downloads AKQuant and its dependencies (AKTools also downloads AKShare), which can exceed the client's timeout and show up as a connection timeout or startup failure. Run it once in a terminal to download everything, then restart the assistant:

```bash
uvx --from "akquant[mcp]" akquant-mcp --help
```

In mainland China, add `"env": {"UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple/"}` to the configuration to use a mirror; set the same environment variable before pre-downloading in a terminal.

## Using with AKTools: AI-driven backtests {: #aktools }

[AKTools](https://aktools.akfamily.xyz/guide/mcp/) is AKShare's official MCP server. With both connected, the assistant can go from data to backtest report on its own:

| Server | Responsible for |
|---|---|
| AKTools (AKShare's official MCP) | Finding AKShare interfaces, checking parameters, fetching data |
| AKQuant | Looking up AKQuant APIs, writing and checking strategies, preparing market data, running backtests, reading trades and equity details |

### One-sentence try

In WorkBuddy, DeepSeek Harness or another assistant, say "install the official MCP servers of AKShare and AKQuant, run an example strategy and report the results"; the assistant installs both, downloads data, writes a strategy, runs the backtest and explains the results. See [One-sentence install](#one-sentence).

### Configuring both servers manually

If the assistant can't install them itself, add both servers:

```json
{
  "mcpServers": {
    "aktools": {
      "command": "uvx",
      "args": ["--from", "aktools", "aktools-mcp"]
    },
    "akquant": {
      "command": "uvx",
      "args": ["--from", "akquant[mcp]", "akquant-mcp", "--root", "/path/to/akquant-demo"]
    }
  }
}
```

For DeepSeek Harness, add two rows to `cordis.patch.yml`:

```yaml
- insert:
    - id: mcp-aktools
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: aktools
        transport: stdio
        command: uvx
        args: ['--from', 'aktools', 'aktools-mcp']
    - id: mcp-akquant
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: akquant
        transport: stdio
        command: uvx
        args: ['--from', 'akquant[mcp]', 'akquant-mcp', '--root', '/path/to/akquant-demo']
```

### How data gets from AKTools to AKQuant {: #aktools-handoff }

The two servers cannot call each other; data is handed over through a local file:

1. The assistant calls AKTools' `save_data` (available since AKTools 0.1.12, stdio only), which writes an interface's full data to a CSV file. Files go to the AKTools data directory, `.aktools/data` under the user's home directory by default; set `AKTOOLS_DATA_DIR` to change it.
2. The assistant passes the file path returned by `save_data`, together with the symbol, to AKQuant's `prepare_data` (`source="file"`) and backtests as usual.

AKQuant reads the same `AKTOOLS_DATA_DIR` variable and falls back to `~/.aktools/data` as well, so no configuration is needed when both use the default. If you change the directory, set the same value in the `env` of both servers.

- `symbol` is required when reading a file from the AKTools directory: the file name is the interface name plus a parameter hash, not a symbol, and omitting it is an error.
- Prefer Sina or Tencent interfaces (such as `stock_zh_a_hist_sina`): volume is in shares. The Chinese column names of the Eastmoney quote interfaces (开盘, 最高, 最低, 收盘, 成交量, 股票代码) are recognized too, but their volume is in lots of 100 shares and AKQuant does not convert it.

Backtest results and suggestions are AI-generated, for learning and research only, and are not investment advice.

## Command-line options {: #options }

| Option | Default | Description |
|---|---|---|
| `--root` | The directory the client starts the server in | Project root. Strategy and data files must be inside it; data files may also be in the AKTools data directory, see [How data gets from AKTools to AKQuant](#aktools-handoff) |
| `--max-runs` | 50 | How many recent backtest results to keep |

`akquant mcp` and `akquant-mcp` are the same command with the same options.

## Tools {: #tools }

| Tool | Purpose |
|---|---|
| `search_api` / `get_api` | Look up API signatures and docs (runtime introspection, matches the installed version), including class members such as `Bar.close` and `BarBatch.missing`, and submodule functions such as `option.black76_price` and `talib.SMA`; `search_api` accepts `kind` to filter by entry type |
| `list_indicators` | List built-in incremental indicators with constructor signature, `update` inputs and output count; multi-output indicators include suggested `outputs=` names |
| `get_guide` | Strategy-writing notes: skeleton, orders, indicators, data format, market rules, options and Greeks, risk limits, drawings, live state variables |
| `check_strategy` | Static check of a strategy file, without executing it: misspelled method names, keyword names, argument counts, attributes that do not exist on callback arguments such as `bar` and `batch`, and `self.I` placement, duplicate names, `outputs=` arity and indicator arguments |
| `prepare_data` | Prepare data: local CSV/Parquet (including files saved by AKTools), synthetic |
| `list_datasets` | List cached datasets (source, rows, symbols, time range) to avoid preparing the same data twice |
| `run_backtest` | Run a backtest in a subprocess; returns core metrics, the first trades and structured errors (the failing strategy line and a fix hint) |
| `list_runs` | List recent backtests (status and core metrics) to avoid re-running them |
| `get_run_details` | Page through trades, orders, daily equity and logs |
| `compare_runs` | Compare the metrics of 2–10 backtests side by side, without re-running |

The writing notes are also available as the resource `akquant://guide/{topic}`, and the full built-in indicator catalog as `akquant://indicators`.

## Limitations {: #limits }

- Phase 1 supports class-based strategies (`Strategy` subclasses) only; for function-style strategies, write a script that calls `run_backtest`.
- The `config` of `run_backtest` covers common cash/fee, matching, session, data-window and strategy-level risk parameters, but not arguments that need Python objects (`instruments` metadata, callables such as `pre_trade_checks`, parameter optimization, report charts); use the Python API for those.
- stdio only: the client starts the server; there is no HTTP mode.

## Working directory {: #workdir }

Data cache and backtest results are stored in `<project root>/.akquant-mcp/` by default; set `AKQUANT_MCP_HOME` to move them. Add it to `.gitignore`:

```text
.akquant-mcp/
```

## Security {: #security }

This is a local development tool with **no sandbox**: `run_backtest` executes the strategy file in a subprocess, with the same trust as running `python strategy.py` yourself. Restricting paths to the project root (data files may also be in the AKTools data directory, `.csv` and `.parquet` only) only keeps the AI from reading other directories by mistake; it is not isolation. Only run strategies you or the assistant just wrote and reviewed; never run strategy files of unknown origin.
