from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scenario_platform.core import (  # noqa: E402
    CATALOG_PATH,
    RUN_DIR,
    Scenario,
    generate_scenarios,
    load_catalog,
    load_replay_points,
    run_batch,
    run_scenario,
    save_catalog,
    serialize_result,
)


st.set_page_config(page_title="自动驾驶仿真场景管理平台", layout="wide")


def scenario_df(scenarios: list[Scenario]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scenario_id": item.scenario_id,
                "name": item.name,
                "recording_id": item.recording_id,
                "frame_range": f"{item.start_frame}-{item.end_frame}",
                "ego_track_id": item.ego_track_id,
                "participants": len(item.participant_track_ids),
                "tags": ", ".join(item.tags),
            }
            for item in scenarios
        ]
    )


def latest_run_payload() -> dict | None:
    runs = sorted(RUN_DIR.glob("*.json"))
    if not runs:
        return None
    return json.loads(runs[-1].read_text(encoding="utf-8"))


def event_records(payload: dict) -> pd.DataFrame:
    rows = []
    for result in payload.get("results", []):
        for event in result.get("events", []):
            rows.append({"scenario_id": result["scenario_id"], **event})
    return pd.DataFrame(rows)


def result_lookup(payload: dict | None) -> dict:
    if payload is None:
        return {}
    return {item["scenario_id"]: item for item in payload.get("results", [])}


def scenario_management_df(scenarios: list[Scenario], payload: dict | None) -> pd.DataFrame:
    lookup = result_lookup(payload)
    rows = []
    for item in scenarios:
        result = lookup.get(item.scenario_id, {})
        rows.append(
            {
                "scenario_id": item.scenario_id,
                "status": result.get("status", "not_run"),
                "recording_id": item.recording_id,
                "frame_range": f"{item.start_frame}-{item.end_frame}",
                "ego_track_id": item.ego_track_id,
                "participants": len(item.participant_track_ids),
                "min_ttc_s": result.get("min_ttc_s"),
                "min_distance_m": result.get("min_distance_m"),
                "event_count": result.get("event_count", 0),
                "tags": ", ".join(item.tags),
            }
        )
    return pd.DataFrame(rows)


def scenario_decision_text(result: dict | None) -> str:
    if not result:
        return "未运行：还没有该场景的回归结果。"
    if result["status"] == "pass":
        return "通过：未发现高危冲突，可作为基线/稳定回归场景。"
    if result.get("min_ttc_s") is not None and result["min_ttc_s"] < 1.5:
        return "失败：TTC 过低，说明当前 ego 与参与车辆存在潜在冲突，需要复盘策略。"
    if result.get("min_distance_m") is not None and result["min_distance_m"] < 2:
        return "失败：车辆距离过近，接近碰撞判定边界。"
    return "失败：存在高危风险事件，需要查看事件明细。"


def vehicle_polygon(row: pd.Series) -> tuple[list[float], list[float]]:
    heading = math.radians(float(row["heading"]))
    ux, uy = math.cos(heading), math.sin(heading)
    vx, vy = -math.sin(heading), math.cos(heading)
    half_l = float(row["length"]) / 2
    half_w = float(row["width"]) / 2
    corners = [
        (half_l, half_w),
        (half_l, -half_w),
        (-half_l, -half_w),
        (-half_l, half_w),
        (half_l, half_w),
    ]
    xs = [float(row["x"]) + lx * ux + wy * vx for lx, wy in corners]
    ys = [float(row["y"]) + lx * uy + wy * vy for lx, wy in corners]
    return xs, ys


def vehicle_front_line(row: pd.Series) -> tuple[list[float], list[float]]:
    heading = math.radians(float(row["heading"]))
    start_x, start_y = float(row["x"]), float(row["y"])
    line_len = max(float(row["length"]) * 0.65, 2.0)
    end_x = start_x + math.cos(heading) * line_len
    end_y = start_y + math.sin(heading) * line_len
    return [start_x, end_x], [start_y, end_y]


st.title("自动驾驶仿真场景管理与批量回归测试平台")
st.caption("基于 inD 自然驾驶轨迹数据：场景库管理、批量运行、异常检测、指标报告与轨迹回放。")

with st.sidebar:
    st.header("操作台")
    max_recordings = st.slider("挖掘录像数量", 1, 10, 4)
    per_recording = st.slider("每段录像场景数", 1, 8, 3)
    if st.button("生成/刷新场景库", use_container_width=True):
        generated = generate_scenarios(max_recordings, per_recording)
        st.success(f"已生成 {len(generated)} 个场景")
        st.rerun()

scenarios = load_catalog()
if not scenarios:
    scenarios = generate_scenarios(max_recordings=4, scenarios_per_recording=3)
latest_payload = latest_run_payload()

tabs = st.tabs(["场景管理", "批量回归", "结果分析", "可视化回放"])

with tabs[0]:
    st.subheader("场景库")
    management_df = scenario_management_df(scenarios, latest_payload)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("场景数量", len(management_df))
    m2.metric("已运行", int((management_df["status"] != "not_run").sum()))
    m3.metric("失败场景", int((management_df["status"] == "fail").sum()))
    m4.metric("风险事件", int(management_df["event_count"].sum()))

    status_filter = st.multiselect(
        "按状态筛选",
        options=["not_run", "pass", "fail"],
        default=["not_run", "pass", "fail"],
    )
    filtered_df = management_df[management_df["status"].isin(status_filter)]
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    selected_detail = st.selectbox("查看场景配置", [item.scenario_id for item in scenarios])
    selected_scenario = next(item for item in scenarios if item.scenario_id == selected_detail)
    selected_result = result_lookup(latest_payload).get(selected_detail)
    d1, d2 = st.columns([0.9, 1.1])
    with d1:
        st.write("场景定义")
        st.json(
            {
                "scenario_id": selected_scenario.scenario_id,
                "recording_id": selected_scenario.recording_id,
                "frame_range": [selected_scenario.start_frame, selected_scenario.end_frame],
                "ego_track_id": selected_scenario.ego_track_id,
                "participant_track_ids": selected_scenario.participant_track_ids,
                "tags": selected_scenario.tags,
            }
        )
    with d2:
        st.write("最新回归结论")
        st.info(scenario_decision_text(selected_result))
        if selected_result:
            st.json(
                {
                    "status": selected_result["status"],
                    "min_ttc_s": selected_result["min_ttc_s"],
                    "min_distance_m": selected_result["min_distance_m"],
                    "event_count": selected_result["event_count"],
                }
            )

    with st.expander("新增自定义场景"):
        col1, col2, col3 = st.columns(3)
        recording_id = col1.number_input("recording_id", min_value=0, value=0)
        start_frame = col2.number_input("start_frame", min_value=0, value=0)
        end_frame = col3.number_input("end_frame", min_value=1, value=125)
        col4, col5 = st.columns(2)
        ego_track_id = col4.number_input("ego_track_id", min_value=0, value=0)
        participants_text = col5.text_input("participant_track_ids", value="1,2,3")
        name = st.text_input("场景名称", value="manual regression scenario")
        tags = st.text_input("标签", value="manual, regression")
        if st.button("保存自定义场景"):
            participants = [int(item.strip()) for item in participants_text.split(",") if item.strip()]
            scenario = Scenario(
                scenario_id=f"MANUAL-{len(scenarios) + 1:03d}",
                name=name,
                recording_id=int(recording_id),
                start_frame=int(start_frame),
                end_frame=int(end_frame),
                ego_track_id=int(ego_track_id),
                participant_track_ids=participants,
                tags=[item.strip() for item in tags.split(",") if item.strip()],
                description="User-defined regression scenario.",
            )
            save_catalog([*scenarios, scenario])
            st.success("已保存")
            st.rerun()

with tabs[1]:
    st.subheader("批量运行")
    selected_ids = st.multiselect(
        "选择要运行的场景",
        options=[item.scenario_id for item in scenarios],
        default=[item.scenario_id for item in scenarios[: min(8, len(scenarios))]],
    )
    selected = [item for item in scenarios if item.scenario_id in selected_ids]
    if st.button("开始批量回归", type="primary", use_container_width=True):
        with st.spinner("正在计算最近距离、TTC、速度、加速度和风险事件..."):
            payload = run_batch(selected)
        st.success(f"完成 Run {payload['run_id']}，通过率 {payload['summary']['pass_rate']}%")
        st.json(payload["summary"])

    st.info("异常规则：最近距离 < 2m、TTC < 1.5s、速度超过限速 10%、加速度 > 3.5m/s²。")

with tabs[2]:
    st.subheader("结果分析")
    payload = latest_payload
    if payload is None:
        st.warning("还没有回归结果，请先在“批量回归”页运行。")
    else:
        summary = payload["summary"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("总场景", summary["total"])
        c2.metric("通过率", f"{summary['pass_rate']}%")
        c3.metric("失败场景", summary["failed"])
        c4.metric("风险事件", summary["event_count"])
        c5.metric("最近距离", f"{summary['global_min_distance_m']} m")

        results_df = pd.DataFrame(payload["results"])
        events_df = event_records(payload)
        chart_col, table_col = st.columns([0.9, 1.1])
        with chart_col:
            fig = px.bar(
                results_df,
                x="scenario_id",
                y="event_count",
                color="status",
                color_discrete_map={"pass": "#2f9e6d", "fail": "#d64545"},
                title="风险事件数",
            )
            st.plotly_chart(fig, use_container_width=True)
        with table_col:
            st.dataframe(
                results_df[
                    [
                        "scenario_id",
                        "status",
                        "min_distance_m",
                        "min_ttc_s",
                        "max_speed_mps",
                        "max_abs_accel_mps2",
                        "event_count",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if not events_df.empty:
            c_left, c_right = st.columns(2)
            with c_left:
                type_counts = events_df.groupby(["event_type", "severity"]).size().reset_index(name="count")
                fig = px.bar(
                    type_counts,
                    x="event_type",
                    y="count",
                    color="severity",
                    title="风险类型分布",
                    color_discrete_map={"high": "#d64545", "medium": "#ff9800"},
                )
                st.plotly_chart(fig, use_container_width=True)
            with c_right:
                top_failures = (
                    events_df.groupby(["scenario_id", "event_type"])
                    .size()
                    .reset_index(name="count")
                    .sort_values("count", ascending=False)
                    .head(8)
                )
                fig = px.bar(top_failures, x="scenario_id", y="count", color="event_type", title="主要失败场景")
                st.plotly_chart(fig, use_container_width=True)

            st.write("事件明细")
            st.dataframe(events_df, use_container_width=True, hide_index=True)

            worst = results_df.sort_values(["status", "event_count"], ascending=[True, False]).iloc[0]
            st.error(
                f"重点复盘：{worst['scenario_id']}，事件数 {worst['event_count']}，"
                f"最小 TTC {worst['min_ttc_s']}s，最近距离 {worst['min_distance_m']}m。"
            )

with tabs[3]:
    st.subheader("轨迹与风险事件回放")
    st.caption("risk event 表示按阈值规则检测到的风险帧/风险车辆位置，不等同于真实碰撞点，也不是未来预测碰撞点。")
    scenario_id = st.selectbox("选择场景", [item.scenario_id for item in scenarios])
    scenario = next(item for item in scenarios if item.scenario_id == scenario_id)
    result = run_scenario(scenario)
    points = pd.DataFrame(load_replay_points(scenario, every_nth_frame=1))

    if points.empty:
        st.warning("该场景没有可回放轨迹点。")
    else:
        available_frames = sorted(points["frame"].unique().tolist())
        event_options = [
            f"{event.frame} | {event.event_type} | ego {event.ego_track_id}"
            + (f" vs {event.other_track_id}" if event.other_track_id is not None else "")
            + f" | value={event.value}"
            for event in result.events
        ]
        jump_event = None
        if event_options:
            jump_event = st.selectbox("快速定位风险事件", ["手动选择帧", *event_options])
        else:
            st.success("该场景没有检测到风险事件，可作为正常回放样例。")

        default_index = 0
        if jump_event and jump_event != "手动选择帧":
            target_frame = int(jump_event.split(" | ", 1)[0])
            if target_frame in available_frames:
                default_index = available_frames.index(target_frame)

        frame_index = st.slider("回放帧", 0, len(available_frames) - 1, default_index)
        frame = int(available_frames[frame_index])
        st.caption(f"当前帧：{frame}")
        history = points[points["frame"] <= frame]
        current = points[points["frame"] == frame]
        current_events = [event for event in result.events if event.frame == frame]
        risk_track_ids = {
            track_id
            for event in current_events
            for track_id in [event.ego_track_id, event.other_track_id]
            if track_id is not None
        }

        fig = go.Figure()
        for track_id, group in history.groupby("track_id"):
            role = group["role"].iloc[0]
            fig.add_trace(
                go.Scatter(
                    x=group["x"],
                    y=group["y"],
                    mode="lines",
                    line={"width": 3 if role == "ego" else 1.5},
                    name=f"{role}-{track_id}",
                )
            )

        event_frames = {event.frame for event in result.events}
        past_event_points = points[(points["frame"].isin(event_frames)) & (points["frame"] <= frame)]
        if not past_event_points.empty:
            fig.add_trace(
                go.Scatter(
                    x=past_event_points["x"],
                    y=past_event_points["y"],
                    mode="markers",
                    marker={"size": 8, "symbol": "x", "color": "#ff9800"},
                    name="risk history",
                    hovertemplate="frame=%{customdata[0]}<br>track=%{customdata[1]}<extra></extra>",
                    customdata=past_event_points[["frame", "track_id"]].values,
                )
            )

        for _, row in current.iterrows():
            is_ego = row["role"] == "ego"
            is_risk = int(row["track_id"]) in risk_track_ids
            body_color = "#d64545" if is_ego else "#2d7dd2"
            if is_risk:
                body_color = "#ff9800"
            xs, ys = vehicle_polygon(row)
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    fill="toself",
                    fillcolor=body_color,
                    line={"color": "#1d2733", "width": 2 if is_ego or is_risk else 1},
                    name=f"{row['role']}-{int(row['track_id'])}",
                    hovertemplate=(
                        "track=%{customdata[0]}<br>role=%{customdata[1]}<br>"
                        "speed=%{customdata[2]} m/s<br>heading=%{customdata[3]} deg<extra></extra>"
                    ),
                    customdata=[[int(row["track_id"]), row["role"], row["speed"], row["heading"]]] * len(xs),
                )
            )
            front_x, front_y = vehicle_front_line(row)
            fig.add_trace(
                go.Scatter(
                    x=front_x,
                    y=front_y,
                    mode="lines",
                    line={"color": "#111827", "width": 3 if is_ego else 2},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[row["x"]],
                    y=[row["y"]],
                    mode="text",
                    text=[str(int(row["track_id"]))],
                    textposition="middle center",
                    textfont={"color": "white", "size": 10},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        if current_events:
            risk_points = current[current["track_id"].isin(risk_track_ids)]
            fig.add_trace(
                go.Scatter(
                    x=risk_points["x"],
                    y=risk_points["y"],
                    mode="markers",
                    marker={"size": 20, "symbol": "circle-open", "color": "#ff9800", "line": {"width": 3}},
                    name="risk event frame",
                    hoverinfo="skip",
                )
            )

        fig.update_layout(
            height=620,
            xaxis_title="xCenter (m)",
            yaxis_title="yCenter (m)",
            xaxis_scaleanchor="y",
            legend_title_text="车辆/轨迹",
        )
        st.plotly_chart(fig, use_container_width=True)

        if current_events:
            st.warning(f"当前帧检测到 {len(current_events)} 个风险事件")
            st.dataframe(pd.DataFrame([event.__dict__ for event in current_events]), use_container_width=True, hide_index=True)
        elif result.events:
            next_events = [event for event in result.events if event.frame > frame]
            if next_events:
                st.info(f"当前帧无风险事件。下一个风险帧：{next_events[0].frame}，类型：{next_events[0].event_type}。")
            else:
                st.info("当前帧无风险事件。该帧之后没有更多风险事件。")

        st.write("当前场景检测结果")
        st.json(serialize_result(result))
