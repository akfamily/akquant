# MCP 服务：让 AI 助手写出能跑的策略

AKQuant 自带一个本地 MCP（Model Context Protocol，模型上下文协议）服务。接入 WorkBuddy、Codex、Cursor、Claude 等 AI 助手后，助手可以查询与本机安装版本一致的 API、静态检查策略、准备数据、运行回测，并读到结构化的结果和报错，形成“写—跑—改”的闭环。

AKQuant 已上架 [MCP 官方注册表](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.akfamily/akquant)，名称为 `io.github.akfamily/akquant`，支持从注册表安装的客户端可以直接搜索添加。

## 可以问什么 {: #examples }

- “用平安银行（000001）近三年的日线，跑一个 5 日与 20 日均线交叉的策略，报告收益、最大回撤和交易次数”
- “检查一下 `strategies/my_strategy.py` 有没有写错的地方，再用合成数据跑一遍”
- “把刚才的策略改成只在均线向上时开仓，再跑一次，和上一次的结果对比”
- “刚才那次回测的第 10 到 20 笔成交是什么？”

想让助手自己找数据、写策略、跑回测，请同时接入 AKShare 的官方 MCP，见[与 AKTools 联用](#aktools)。最快的接入方法是对助手说一句“安装 AKShare 和 AKQuant 的官方 MCP”，见[一句话安装](#one-sentence)。

## 一句话安装 {: #one-sentence }

WorkBuddy、DeepSeek Harness、Codex、Claude Code 等能自己改配置的 AI 助手，直接说一句话就能装好：

> 安装 AKShare 和 AKQuant 的官方 MCP

助手会自己写好两个服务的配置。想让它接着把事情做完，可以说得更完整：

> 安装 AKShare 和 AKQuant 各自的官方 MCP，项目目录用 /path/to/akquant-demo，运行一个示例策略并报告结果

几点说明：

- 需要先[安装 uv](https://docs.astral.sh/uv/getting-started/installation/)，两个服务都由 `uvx` 启动。
- 最好说明项目目录（AKQuant 的 `--root`），策略和数据文件都放在里面；不说时助手会自己选一个，请留意它选的位置。
- 装好后多数助手要重启或重新加载 MCP 才能看到新工具；第一次启动要下载依赖，可能要等几分钟，见[第一次启动很慢](#first-start)。
- 助手没能装好，或者用的是 Cursor、Claude Desktop 这类要手动改配置的客户端时，按下面的方法手动配置。

## 手动配置 {: #clients }

推荐用 [uv](https://docs.astral.sh/uv/) 的 `uvx` 启动：它会自动下载 AKQuant 并在独立环境中运行，**不需要事先安装 AKQuant，也不需要手动启动服务**。请先[安装 uv](https://docs.astral.sh/uv/getting-started/installation/)，再建好一个项目目录（下文的 `/path/to/akquant-demo`），策略文件和数据文件都要放在这个目录里。

=== "WorkBuddy"

    最简单的方法是直接对 WorkBuddy 说“安装 AKQuant 的官方 MCP，项目目录用 /path/to/akquant-demo”，它会自己完成配置。

    也可以手动添加：在 WorkBuddy 的连接器（MCP）设置中粘贴下面的配置，或者编辑用户目录下的 `.workbuddy/mcp.json`（macOS 和 Linux 上是 `~/.workbuddy/mcp.json`，Windows 上是 `%USERPROFILE%\.workbuddy\mcp.json`）：

    ```json
    {
      "mcpServers": {
        "akquant": {
          "command": "uvx",
          "args": ["--from", "akquant[mcp]", "akquant-mcp", "--root", "/path/to/akquant-demo"],
          "env": {"UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple/"}
        }
      }
    }
    ```

    `env` 中的镜像源用来加快国内下载，在国外可以去掉。连接器显示绿色圆点即表示已连接。只想在某个项目中使用时，把配置写到项目目录下的 `.workbuddy/mcp.json`。

=== "DeepSeek Harness"

    最简单的方法是直接对 DeepSeek Harness 说“安装 AKShare 和 AKQuant 的官方 MCP，项目目录用 /path/to/akquant-demo”。下面是手动配置的写法，也可以用来核对它写得对不对。

    DeepSeek Harness（`dsh`）不读 `mcp.json`，MCP 服务写在 profile 的 `cordis.patch.yml` 里，每个服务是一条 `@deepseek-ai/dsh-mcp-client` 插件配置。编辑 `~/.dsh/profiles/web/cordis.patch.yml`（Windows 上是 `%USERPROFILE%\.dsh\profiles\web\cordis.patch.yml`；想对所有 profile 生效时写 `~/.dsh/cordis.patch.yml`），在已有内容后面追加：

    ```yaml
    - insert:
        - id: mcp-akquant
          name: '@deepseek-ai/dsh-mcp-client'
          config:
            serverName: akquant
            transport: stdio
            command: uvx
            args: ['--from', 'akquant[mcp]', 'akquant-mcp', '--root', '/path/to/akquant-demo']
            env:
              UV_INDEX_URL: https://mirrors.aliyun.com/pypi/simple/
    ```

    - 文件里可能已有别的配置，**追加，不要覆盖**。`serverName` 在所有 MCP 服务里必须唯一，接入后工具名形如 `mcp__akquant__run_backtest`。
    - 保存后 dsh 会自动重连 MCP 服务；没有生效时重启 `dsh web`。用 `dsh --profile web --dump-config` 可以确认配置里有 `mcp-akquant` 这一条。
    - dsh 不经过 shell 直接启动 `command`，找不到 `uvx` 时把它换成 `uvx` 的完整路径（Windows 上用 `where uvx` 查看，macOS 和 Linux 上用 `which uvx`）。
    - 第一次启动要下载依赖，工具可能过一会儿才出现，见[第一次启动很慢](#first-start)。

=== "Codex"

    可以直接对 Codex 说“安装 AKShare 和 AKQuant 的官方 MCP”，也可以在命令行中运行：

    ```bash
    codex mcp add akquant -- uvx --from "akquant[mcp]" akquant-mcp --root /path/to/akquant-demo
    ```

    第一次启动需要下载依赖，可以在 `~/.codex/config.toml` 的 `[mcp_servers.akquant]` 下加上 `startup_timeout_sec = 120` 延长等待时间，见[第一次启动很慢](#first-start)。

=== "Cursor"

    把下面的配置加入项目的 `.cursor/mcp.json`，或全局的 `~/.cursor/mcp.json`：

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

    可以直接对 Claude Code 说“安装 AKShare 和 AKQuant 的官方 MCP”，也可以在项目目录中运行：

    ```bash
    claude mcp add akquant -- uvx --from "akquant[mcp]" akquant-mcp --root /path/to/akquant-demo
    ```

=== "Claude Desktop"

    编辑 `claude_desktop_config.json`（macOS 上在 `~/Library/Application Support/Claude/`，Windows 上在 `%APPDATA%\Claude\`），加入与 Cursor 相同的 `mcpServers` 配置，然后重启 Claude Desktop。

配置说明：

- **`--root` 换成你自己的目录**，例如 macOS 上的 `/Users/<用户名>/akquant-demo`。Windows 路径写进 JSON 时用正斜杠（如 `D:/akquant-demo`），或把 `\` 写成 `\\`。不传 `--root` 时取客户端启动服务的目录，各客户端不一样，建议总是显式传入。
- **已经用 pip 安装了 AKQuant**（`pip install "akquant[mcp]"`）时，可以把 `uvx --from "akquant[mcp]" akquant-mcp` 换成 `akquant-mcp`；它必须在 PATH 上，装在 uv/venv 环境里时请写可执行文件的绝对路径。
- **桌面应用报找不到 `uvx`**（如 `spawn uvx ENOENT`）：Claude Desktop、Cursor 等不一定能读到命令行的 PATH，请把 `"command": "uvx"` 改为 `uvx` 的完整路径（Windows 上用 `where uvx` 查看，macOS 和 Linux 上用 `which uvx`）。
- `akquant[mcp]` 只包含 MCP SDK，不带 AKShare：AKQuant 的 MCP 不联网取数。真实行情由 AKTools 取回并存成文件，见[数据怎么从 AKTools 交给 AKQuant](#aktools-handoff)。

### 第一次启动很慢 {: #first-start }

第一次启动时 `uvx` 要下载 AKQuant 等依赖（AKTools 还要下载 AKShare），可能超过客户端的等待时间，表现为连接超时或启动失败。可以先在命令行中运行一次，下载完成后再重启 AI 助手：

```bash
uvx --from "akquant[mcp]" akquant-mcp --help
```

国内网络下载较慢时，在配置中加上 `"env": {"UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple/"}` 使用镜像源；在命令行中预先下载时，也可以先设置同名环境变量。

## 与 AKTools 联用：AI 自动回测 {: #aktools }

[AKTools](https://aktools.akfamily.xyz/guide/mcp/) 是 AKShare 的官方 MCP 服务。两个服务一起接入后，助手可以完成从数据到回测报告的全过程：

| 服务 | 负责 |
|---|---|
| AKTools（AKShare 官方 MCP） | 查找 AKShare 的接口、查看参数、取回数据 |
| AKQuant | 查询 AKQuant 的 API、编写并检查策略、准备行情数据、运行回测、读取成交与权益明细 |

### 一句话体验

在 WorkBuddy、DeepSeek Harness 等助手中输入“安装 AKShare 和 AKQuant 各自的官方 MCP，运行一个示例策略并报告结果”，助手会自己完成安装，然后下载数据、编写策略、运行回测并解读结果，见[一句话安装](#one-sentence)。

### 手动配置两个服务

助手没能自动安装时，把两个服务都加进配置：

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

DeepSeek Harness 在 `cordis.patch.yml` 里写两条：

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

### 数据怎么从 AKTools 交给 AKQuant {: #aktools-handoff }

两个服务不能直接互相调用，数据通过本机文件交接：

1. 助手调用 AKTools 的 `save_data`（AKTools 0.1.12 起提供，只在 stdio 方式下可用），把接口的完整数据存成 CSV。文件写在 AKTools 的数据目录，默认是用户目录下的 `.aktools/data`，可以用环境变量 `AKTOOLS_DATA_DIR` 修改。
2. 助手把 `save_data` 返回的文件路径和标的代码交给 AKQuant 的 `prepare_data`（`source="file"`），之后照常回测。

AKQuant 读同一个环境变量 `AKTOOLS_DATA_DIR`，未设置时同样取 `~/.aktools/data`，所以两边都用默认值时不需要任何配置。修改了这个目录时，要在两个服务的 `env` 里都设置成同一个值。

- 读取 AKTools 目录里的文件时必须传 `symbol`：文件名是“接口名加参数哈希”，不是标的代码，不传会报错。
- 取数时优先用新浪财经、腾讯的接口（如 `stock_zh_a_hist_sina`）：成交量单位是“股”。东方财富行情接口的中文列名（开盘、最高、最低、收盘、成交量、股票代码）也能识别，但成交量单位是“手”，AKQuant 不做换算。

回测结果与改进建议由 AI 生成，仅供学习和研究，不构成投资建议。

## 命令行参数 {: #options }

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--root` | 客户端启动服务的目录 | 项目根目录。策略文件和数据文件都必须位于这个目录内；数据文件另外允许 AKTools 的数据目录，见[数据怎么从 AKTools 交给 AKQuant](#aktools-handoff) |
| `--max-runs` | 50 | 保留最近多少次回测结果 |

`akquant mcp` 与 `akquant-mcp` 是同一个命令，参数相同。

## 工具清单 {: #tools }

| 工具 | 作用 |
|---|---|
| `search_api` / `get_api` | 查 API 签名与文档（运行时内省，与本机版本一致），包括 `Bar.close`、`BarBatch.missing` 这类类成员与 `option.black76_price`、`talib.SMA` 这类子模块函数；`search_api` 可用 `kind` 限定类型 |
| `list_indicators` | 列出内置增量指标及构造签名、`update` 输入列、输出分量数；多输出指标给出建议的 `outputs=` 分量名 |
| `get_guide` | 写策略要点：骨架、下单、指标、数据格式、市场规则、期权与 Greeks、风险限额、绘图、实盘状态变量 |
| `check_strategy` | 静态检查策略文件，不执行代码：拼错的方法名、参数名、实参个数，`bar`、`batch` 等回调入参上不存在的属性，以及 `self.I` 的声明位置、重名、`outputs=` 分量数和指标参数 |
| `prepare_data` | 准备数据：本地 CSV/Parquet（含 AKTools 存下的文件）、合成数据 |
| `list_datasets` | 列出已缓存的数据集（来源、行数、标的、起止时间），避免重复准备 |
| `run_backtest` | 在子进程中回测，返回核心指标、前几笔成交和结构化报错（出错的策略行号与修改提示） |
| `list_runs` | 列出最近的回测（状态与核心指标），避免重复回测 |
| `get_run_details` | 分页读取成交、委托、日频权益和日志 |
| `compare_runs` | 把 2~10 次回测的指标并排对比，不重跑 |

写作要点同时以 resource `akquant://guide/{topic}` 的形式提供，内置指标全量目录以 `akquant://indicators` 提供。

## 限制 {: #limits }

- 一期只支持类式策略，即 `Strategy` 子类；函数式写法请直接写脚本调用 `run_backtest`。
- `run_backtest` 的 `config` 覆盖常用的资金费用、撮合、交易时段、数据窗口与策略级风控参数，但不支持需要 Python 对象的参数（合约元数据 `instruments`、`pre_trade_checks` 等函数、参数优化、报告图表）；这些请直接用 Python API。
- 只支持 stdio 方式，由客户端启动服务；不提供 HTTP 方式。

## 工作目录 {: #workdir }

数据缓存和回测结果默认保存在 `<项目根>/.akquant-mcp/`，可以用环境变量 `AKQUANT_MCP_HOME` 改到别处。建议把它加进 `.gitignore`：

```text
.akquant-mcp/
```

## 安全说明 {: #security }

这是本地开发工具，**不做沙箱**：`run_backtest` 在子进程中执行策略文件，信任程度与你自己运行 `python strategy.py` 相同。路径限制在项目根目录内（数据文件另外允许 AKTools 的数据目录，且只读 `.csv` 和 `.parquet`），只是为了防止 AI 误读其他目录，不是安全隔离。请只运行自己或助手刚写好、看过内容的策略，不要运行来源不明的策略文件。
