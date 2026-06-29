# 自动驾驶仿真场景管理与批量回归测试平台

这是一个面向简历项目复现的 Streamlit 平台版 demo，基于本仓库已有的 inD Dataset 轨迹数据实现：

- 场景管理：从真实轨迹数据自动挖掘多个回归测试场景，也支持手动新增场景。
- 批量运行：一次性运行多个场景，生成 JSON、CSV 和 HTML 报告。
- 异常检测：自动检测最近距离、TTC、超速和急加速度风险。
- 结果分析：展示通过率、失败场景数、风险事件数、指标表格和柱状图。
- 可视化回放：按帧查看车辆轨迹、ego 车辆、参与车辆和风险事件。

## 推荐操作流程

1. 安装依赖：

```bash
python -m pip install -r requirements.txt
```

2. 生成场景库：

```bash
python -m src.scenario_platform.core generate --max-recordings 4 --scenarios-per-recording 3
```

3. 运行一次批量回归：

```bash
python -m src.scenario_platform.core run
```

4. 启动 Streamlit 平台：

```bash
streamlit run app/streamlit_app.py
```

## 产物说明

- `data/scenarios.json`：场景库。
- `data/scenario_runs/*.json`：每次批量回归的完整结果。
- `data/scenario_runs/*.csv`：批量回归指标表。
- `reports/regression_report_*.html`：可直接打开的回归报告。

## 异常检测规则

- `near_collision`：车辆中心距离小于 `2m`。
- `low_ttc`：TTC 小于 `1.5s` 且距离小于 `12m`。
- `speeding`：ego 速度超过数据集限速的 `110%`。
- `harsh_acceleration`：ego 合加速度超过 `3.5m/s²`。

这些阈值可在 `src/scenario_platform/core.py` 中调整，用于模拟不同版本算法或不同安全策略下的批量回归门禁。
