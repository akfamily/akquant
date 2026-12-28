"""MCP 薄层: 把 service 函数注册成工具和 resource.

只做参数转换与错误包装(ServiceError -> ToolError); 业务逻辑都在
``service`` 子包, 那里不依赖 mcp SDK。工具返回注解必须写成
``dict[str, Any]``(内置泛型): 裸 ``dict`` 不生成 structured_content,
``typing.Dict[str, Any]`` 会被包成 ``{"result": ...}``。
"""

import sys
import traceback
from typing import Any, Callable, Dict, Literal, Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError

from .service import ServiceError, api_index, check, data, guides, indicators, runs
from .service.paths import ServiceConfig

INSTRUCTIONS = (
    "AKQuant 策略开发助手。推荐流程: get_guide() 看要点 -> search_api / "
    "get_api / list_indicators 查接口与内置指标 -> 写策略文件 -> check_strategy "
    "-> prepare_data -> run_backtest -> 按 error.user_frames 与 hint 修改后重跑; "
    "明细用 get_run_details 分页读取, 已有的数据集与回测用 list_datasets / "
    "list_runs 查看。只支持类式 Strategy 子类; 路径须在项目根"
    "目录内(数据文件另外允许 AKTools 的数据目录)。本服务不联网取数。真实行情: "
    "用 AKTools(AKShare 的 MCP)的 save_data 把数据存成 CSV, 再把返回的 path "
    "连同 symbol 交给 prepare_data(source=file); 没有接入 AKTools 时用项目目录里"
    "已有的数据文件, 或用 synthetic 先验证策略能跑通。回测在子进程中执行, "
    "不做沙箱。"
)


def _call(fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    try:
        return fn()
    except ServiceError as exc:
        raise ToolError(str(exc)) from exc
    except Exception as exc:
        # SDK 对非 ToolError 只回 "Error executing tool X", 模型看不到原因
        traceback.print_exc(file=sys.stderr)
        raise ToolError(f"内部错误 {type(exc).__name__}: {exc}") from exc


def build_server(cfg: ServiceConfig) -> MCPServer:
    """构造注册好全部工具与 guide resource 的 MCPServer."""
    from .. import __version__

    srv = MCPServer(
        "akquant",
        instructions=INSTRUCTIONS,
        version=__version__,
        website_url="https://akquant.akfamily.xyz/guide/mcp/",
    )

    @srv.tool()
    def search_api(
        query: str, limit: int = 20, kind: Optional[str] = None
    ) -> dict[str, Any]:
        """按关键词搜索 AKQuant 公开 API.

        范围: akquant 顶层导出、Strategy 的方法与属性(含 state_variables)、
        run_backtest 的参数(名称形如 run_backtest.initial_cash)、其余导出类的
        成员(名称形如 Bar.close、BarBatch.missing)、子模块函数(名称形如
        option.black76_price、talib.SMA)。名称命中排在 docstring 命中之前。
        kind 可限定类型(class、function、method、property、attribute、
        constant、parameter)。返回名称、类型与一句摘要; 详情用 get_api。
        """
        return _call(lambda: api_index.search_api(query, limit, kind))

    @srv.tool()
    def get_api(name: str) -> dict[str, Any]:
        """返回一个 API 的完整签名与 docstring.

        name 例: run_backtest、Strategy.buy、Strategy.I、
        run_backtest.initial_cash、Bar.close、BarBatch.missing。找不到时
        错误信息里给出相近名称。
        """
        return _call(lambda: api_index.get_api(name))

    @srv.tool()
    def list_indicators(query: Optional[str] = None) -> dict[str, Any]:
        """列出内置增量指标及其构造参数、update 输入列、输出分量数.

        用于写 self.I(...) 声明前确认指标名、构造参数与多输出分量; query 按
        名称子串过滤(不区分大小写)。多输出指标给出建议的 outputs= 分量名。
        返回 name、signature、inputs、outputs、output_names、doc。
        """
        return _call(lambda: indicators.list_indicators(query))

    @srv.tool()
    def get_guide(topic: Optional[str] = None) -> dict[str, Any]:
        """读取写策略要点.

        不传 topic 返回主题列表; 传 topic(如 strategy-skeleton、indicators)
        返回该篇 Markdown 全文。写新策略前先读 strategy-skeleton。
        """
        return _call(lambda: guides.get_guide(topic))

    @srv.tool()
    def check_strategy(
        path: str, strategy_attr: Optional[str] = None
    ) -> dict[str, Any]:
        """静态检查策略文件(不执行代码).

        path 相对项目根目录。返回 ok、类信息与 diagnostics(语法错误、
        找不到/多个 Strategy 子类、拼错的 self 方法、Strategy 方法的错误
        关键字参数或实参个数、回调入参上不存在的属性(如 bar.clsoe)、
        on_bar 里的 self.I 等)。文件有多个 Strategy 子类时用 strategy_attr
        指定类名。
        """
        return _call(lambda: check.check_strategy(cfg, path, strategy_attr))

    @srv.tool()
    def prepare_data(spec: Dict[str, Any]) -> dict[str, Any]:
        """准备回测数据并缓存, 返回 dataset_id 与摘要(含 issues).

        spec.source 二选一:
        file: {"source": "file", "path": "data/x.csv", "symbol"?, "timezone"?},
        path 须在项目根目录或 AKTools 数据目录内。读 AKTools save_data 存下的
        文件时, path 填它返回的路径并必须传 symbol(如 "600519"); 取数时优先
        选新浪财经、腾讯的接口(成交量单位是股; 东方财富行情接口的中文列名
        也认, 但成交量单位是手, 不做换算);
        synthetic: {"source": "synthetic", "symbols"?, "start"?, "end"?,
        "freq"?: "1d"|"1m", "seed"?}(只用于验证能跑通)。
        """
        return _call(lambda: data.prepare_data(cfg, spec))

    @srv.tool()
    def list_datasets(limit: int = 20) -> dict[str, Any]:
        """列出已缓存的数据集(按最近使用倒序).

        返回 dataset_id、来源、行数、标的与起止时间; 已有数据直接拿来跑
        run_backtest, 不必重复 prepare_data。
        """
        return _call(lambda: data.list_datasets(cfg, limit))

    @srv.tool()
    def run_backtest(
        path: str,
        dataset_id: str,
        config: Optional[Dict[str, Any]] = None,
        strategy_params: Optional[Dict[str, Any]] = None,
        strategy_attr: Optional[str] = None,
        timeout_s: int = 120,
    ) -> dict[str, Any]:
        """在子进程中回测策略文件, 返回 status(ok/error/timeout)与摘要.

        config 常用字段: 资金与费用(initial_cash, commission_rate,
        commission_policy, stamp_tax_rate, transfer_fee_rate, min_commission)、
        撮合(slippage, volume_limit_pct)、市场规则与时段(
        default_sellable_after_days, lot_size, timezone, sessions,
        trading_calendar)、数据窗口(symbols, start_time,
        end_time, history_depth, warmup_period, catalog_path, broker_profile)、
        风险与策略运行时(risk_config, strategy_runtime_config,
        runtime_config_override, strategy_id, strategy_max_order_value,
        strategy_max_order_size, strategy_max_position_size,
        strategy_max_daily_loss, strategy_max_drawdown)。
        slippage 必须是字典, 如 {"type": "percent", "value": 0.0002};
        {"type": "zero"} 表示关闭滑点(含覆盖 broker_profile 模板的滑点)。
        catalog_path 等路径字段的相对路径按项目根目录解析。
        strategy_params 只能传类体里 IntParam 等声明过的参数。失败时看
        error.phase、error.user_frames(策略文件里的行号; 指标声明引起、在
        框架里抛出的错误指回 self.I 声明行)与 error.hint。
        每次调用都重新加载文件, 改完直接重跑即可。
        """
        return _call(
            lambda: runs.run_backtest(
                cfg,
                path,
                dataset_id,
                config=config,
                strategy_params=strategy_params,
                strategy_attr=strategy_attr,
                timeout_s=timeout_s,
            )
        )

    @srv.tool()
    def get_run_details(
        run_id: str,
        section: Literal["trades", "orders", "equity", "logs"],
        offset: int = 0,
        limit: int = 100,
    ) -> dict[str, Any]:
        """分页读取一次回测的成交、委托(含拒单原因)、日频权益或日志."""
        return _call(lambda: runs.get_run_details(cfg, run_id, section, offset, limit))

    @srv.tool()
    def list_runs(limit: int = 20) -> dict[str, Any]:
        """列出最近的回测(按时间倒序), 含状态与核心指标.

        用于确认已经跑过哪些回测、收益率与成交笔数, 避免重复回测;
        单个回测的明细仍用 get_run_details。
        """
        return _call(lambda: runs.list_runs(cfg, limit))

    @srv.tool()
    def compare_runs(run_ids: list[str]) -> dict[str, Any]:
        """把 2~10 次回测的核心指标并排对比, 不重跑.

        先 list_runs 找到 run_id; 用于比较不同参数或修改前后的 metrics。
        返回每个 run 的 status、elapsed_s 与 metrics, 以及指标键的并集。
        """
        return _call(lambda: runs.compare_runs(cfg, run_ids))

    @srv.resource("akquant://guide/{topic}", mime_type="text/markdown")
    def guide_resource(topic: str) -> str:
        """AKQuant 写策略要点(Markdown)."""
        try:
            return str(guides.get_guide(topic)["content"])
        except ServiceError as exc:
            raise ResourceError(str(exc)) from exc

    @srv.resource("akquant://indicators", mime_type="text/markdown")
    def indicators_resource() -> str:
        """AKQuant 内置增量指标全量目录(Markdown)."""
        try:
            return indicators.indicators_markdown()
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    return srv
