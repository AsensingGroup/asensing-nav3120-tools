# asensing-nav3120-tools

面向 NAV3120SAA-P 客户版的 GNSS 日志分析工具集。核心是一个确定性的本地命令行工具（CLI），读取 NMEA 与 RTCM3 日志，输出可复核的 JSON 证据、一级故障分类（`D01/D02/S01/E01/Q01`）和脱敏的交接摘要。仓库同时提供两份面向本地 AI Agent 的操作流程（`skills/`）。

CLI 命令为 `nav3120-tools`，`fae` 是等价的别名；两者与 `python -m fae` 均指向同一入口。核心 CLI 仅依赖 Python 标准库；可选的 `matplotlib` 用于生成静态 PNG 图表。

## 主要能力

**支持的协议与格式**

| 类别 | 内容 |
| --- | --- |
| 标准 NMEA 0183 | `GGA`、`GSV`、`RMC`、`GSA`、`VTG` |
| 扩展 NMEA | `$AGSTD`（位置、速度和航向的标准差） |
| 标准 RTCM3 | MSM7 等观测消息，`1005/1013` 等站点消息，广播星历 `1019/1020/1042/1044/1046` |
| 扩展 `RTCM 888` | 子类型 `11`、`12`、`13` 等（电离层、UTC、SBAS 电离层格网） |
| 扩展 `RTCM 4074` | 全部 8 个子类型：`0x0FF`（5 Hz 定位）、`0x0FE`、`0x0FD`、`0x0FB`、`0x0E6`、`0x0E4`、`0x0E1`、`0x0E0` |
| RINEX | RINEX 3/4 导航文件（NAV） |

**13 个 CLI 子命令**

`probe`、`analyze`、`signal`、`rtcm`、`split-rtcm`、`ephemeris`、`accuracy`、`eval`、`compare`、`plot`、`export`、`diagnose`、`report`。参数、输出和退出码见 [CLI 参考](docs/cli-reference.md)。

**零外部依赖与本地优先**

- 核心 CLI 只使用 Python 标准库，要求 Python >= 3.11。
- 可选的 `matplotlib`（`.[plot]` extra）只用于静态 PNG；交互 HTML 绘图不需要它。
- 客户原始 GNSS 日志只在本地处理。本地 Agent 通过 `diagnose` 与 `report` 得到脱敏的分类结果和初步摘要（`D01/D02/S01/E01/Q01`），摘要不含原始坐标轨迹。

## 快速开始

需要 Python 3.11 或更高版本和 [uv](https://docs.astral.sh/uv/)。在仓库根目录执行：

```bash
uv venv --python 3.11
uv pip install -e .
uv pip install -e ".[plot]"   # 可选：静态 PNG 图表
```

分析一份日志的典型流程：

```bash
nav3120-tools probe --input field.log > probe.json
nav3120-tools analyze --gga field.nmea > analyze.json
nav3120-tools rtcm --rtcm rover.rtcm > rtcm.json
nav3120-tools accuracy --nmea field.nmea --mode rtk --truth truth.txt > accuracy.json
nav3120-tools diagnose --gga-report analyze.json --rtcm-report rtcm.json \
  --accuracy-report accuracy.json --mode rtk > diagnose.json
nav3120-tools report --diagnose-report diagnose.json --gga-report analyze.json \
  --rtcm-report rtcm.json --accuracy-report accuracy.json \
  --case-id CASE-001 --output handoff.md
```

说明：

- `diagnose` 和 `report` 只读取前序命令保存的 JSON，不再读取原始日志（使用 `--charts-dir` 时除外）。
- `report` 默认把 Markdown 写到 stdout；`--output` 同时保存到文件；`--format json` 输出包含 Markdown 的 JSON。
- 加 `--charts-dir DIR`（需要 `.[plot]`）可把静态图表嵌入交接报告。
- 退出码：`0` 成功，`1` 参数或输入错误，`2` 命令完成但没有可用数据。

字段、阈值和判据见 [CLI 参考](docs/cli-reference.md) 与 [一级技术支持指南](docs/support-guide.md)。

## 配合本地 AI Agent 使用

在仓库根目录启动本地 AI Agent（如 Copilot、Claude Code、Codex、Cursor 等）即可直接使用，无需全局安装：

1. 按上方“快速开始”在仓库根目录创建 `.venv` 并安装依赖；
2. 在仓库根目录启动 AI Agent，直接提供仓库外部日志路径（例如 `<log-dir>/field.nmea`）和排查或评估目标；
3. Agent 在未激活 `.venv` 时通过 `uv run nav3120-tools ...`（或核心命令 `python -m fae ...`）执行分析，并将中间 JSON、图表和报告输出到仓库外的工作目录。

使用边界：

- 不要将客户原始日志或真值轨迹复制到仓库目录内；
- 当 Agent 读取仓库外部日志目录弹出访问确认时，按提示授予只读访问权限即可。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| `fae/` | 仅用标准库的分析内核与 CLI（包名 `fae`，CLI 为 `nav3120-tools`） |
| `fae_plot/` | 可选的 Matplotlib 静态 PNG 绘图包 |
| [docs/](docs/) | CLI 参考、一级技术支持指南和版本化 JSON Schema（`docs/schemas/`） |
| [skills/](skills/) | 面向本地 AI Agent 的操作流程 |
| `scripts/` | 仓库边界检查脚本 |
| `tests/` | 单元测试与合成测试数据 |

## 文档导航

| 读者 | 文档 | 查阅内容 |
| --- | --- | --- |
| 用户与技术支持 | [CLI 参考](docs/cli-reference.md) | 13 个子命令、参数、退出码和 JSON Schema |
| 用户与技术支持 | [一级技术支持指南](docs/support-guide.md) | 故障规则、解状态与精度口径、协议解读、证据边界和交接清单 |
| AI Agent | [工单排查](skills/gnss-case-analysis/SKILL.md) | 探测输入、建立证据、分类并生成脱敏交接报告 |
| AI Agent | [现场评估](skills/gnss-field-eval/SKILL.md) | 单设备评估、多设备对比、双轨迹比较和绘图 |
| AI Agent | [Agent 指令](AGENTS.md) | 仓库约束和验证要求 |
| 贡献者 | [贡献指南](CONTRIBUTING.md) | 数据安全边界、贡献流程和架构规则 |
| 贡献者 | [代码规范](CODING_STANDARDS.md) | 命名、结构、输出约定和评审要点 |

## 数据边界

- 客户原始日志、真值轨迹和坐标不得提交到仓库，也不得写入共享报告。
- 仓库只保存合成或获准脱敏的测试数据。共享报告、图表和导出文件前，按[贡献指南](CONTRIBUTING.md)检查数据边界。
- 诊断结论只描述可观测现象；根因由算法负责人确认。

## 许可声明

本仓库及其代码、文档与协议解析实现归 Guangzhou ASENSING Technology Co., Ltd.（Asensing）所有，仅限授权客户及评估合作伙伴在内部配合 NAV3120SAA-P 产品使用，禁止未经书面授权的再分发或用于竞品开发。完整条款见 [LICENSE](LICENSE)。
