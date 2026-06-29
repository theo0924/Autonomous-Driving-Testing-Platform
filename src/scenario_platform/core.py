from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "inD-dataset-v1.1" / "data"
CATALOG_PATH = ROOT / "data" / "scenarios.json"
RUN_DIR = ROOT / "data" / "scenario_runs"
REPORT_DIR = ROOT / "reports"


@dataclass
class Scenario:
    scenario_id: str
    name: str
    recording_id: int
    start_frame: int
    end_frame: int
    ego_track_id: int
    participant_track_ids: list[int]
    tags: list[str]
    description: str


@dataclass
class RiskEvent:
    frame: int
    event_type: str
    severity: str
    ego_track_id: int
    other_track_id: int | None
    value: float
    threshold: float
    message: str


@dataclass
class ScenarioResult:
    scenario_id: str
    status: str
    recording_id: int
    frame_range: list[int]
    ego_track_id: int
    participant_count: int
    min_distance_m: float | None
    min_ttc_s: float | None
    max_speed_mps: float
    max_abs_accel_mps2: float
    event_count: int
    events: list[RiskEvent]


def _dataset_file(recording_id: int, suffix: str) -> Path:
    return DATASET_DIR / f"{recording_id:02d}_{suffix}.csv"


def discover_recordings(limit: int | None = None) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(DATASET_DIR.glob("*_recordingMeta.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            meta = next(csv.DictReader(f))
        rows.append(
            {
                "recording_id": int(meta["recordingId"]),
                "location_id": int(meta["locationId"]),
                "frame_rate": float(meta["frameRate"]),
                "speed_limit_mps": float(meta["speedLimit"]),
                "duration_s": float(meta["duration"]),
                "num_tracks": int(meta["numTracks"]),
                "num_vehicles": int(meta["numVehicles"]),
                "num_vrus": int(meta["numVRUs"]),
            }
        )
    return rows[:limit] if limit else rows


def load_catalog(path: Path = CATALOG_PATH) -> list[Scenario]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [Scenario(**item) for item in data]


def save_catalog(scenarios: Iterable[Scenario], path: Path = CATALOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([asdict(item) for item in scenarios], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _read_meta(recording_id: int) -> dict:
    with _dataset_file(recording_id, "recordingMeta").open(newline="", encoding="utf-8") as f:
        return next(csv.DictReader(f))


def _read_track_meta(recording_id: int) -> list[dict]:
    with _dataset_file(recording_id, "tracksMeta").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _iter_track_rows(recording_id: int, start_frame: int, end_frame: int) -> Iterable[dict]:
    with _dataset_file(recording_id, "tracks").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            if frame < start_frame or frame > end_frame:
                continue
            yield row


def generate_scenarios(max_recordings: int = 6, scenarios_per_recording: int = 4) -> list[Scenario]:
    scenarios: list[Scenario] = []
    for rec in discover_recordings(limit=max_recordings):
        recording_id = rec["recording_id"]
        track_meta = _read_track_meta(recording_id)
        frames = _load_recording_frames(recording_id)
        vehicle_tracks = [
            item
            for item in track_meta
            if item["class"] in {"car", "truck_bus"} and int(item["numFrames"]) >= 125
        ]
        vehicle_tracks.sort(key=lambda item: int(item["numFrames"]), reverse=True)

        candidates: list[tuple[tuple[float, float, float], dict, int, int, list[int]]] = []
        for item in vehicle_tracks[: min(30, len(vehicle_tracks))]:
            initial = int(item["initialFrame"])
            final = int(item["finalFrame"])
            ego = int(item["trackId"])
            starts = sorted(
                {
                    initial,
                    initial + 60,
                    initial + max(0, (final - initial - 125) // 2),
                    max(initial, final - 125),
                }
            )
            for start in starts:
                end = min(final, start + 125)
                if end - start < 80:
                    continue
                score, participants = _score_window_from_frames(frames, start, end, ego, limit=8)
                if score[0] <= 0 or score[2] < 1.0:
                    continue
                candidates.append((score, item, start, end, participants))

        selected = _select_diverse_candidates(candidates, scenarios_per_recording)
        for idx, (_, item, start, end, participants) in enumerate(selected):
            ego = int(item["trackId"])
            tags = ["intersection", "trajectory-replay"]
            if rec["num_vrus"] > 0:
                tags.append("vru-mixed")
            scenarios.append(
                Scenario(
                    scenario_id=f"IND-{recording_id:02d}-{idx + 1:02d}",
                    name=f"recording {recording_id:02d} / ego {ego}",
                    recording_id=recording_id,
                    start_frame=start,
                    end_frame=end,
                    ego_track_id=ego,
                    participant_track_ids=participants,
                    tags=tags,
                    description="Auto-mined regression scenario from inD naturalistic intersection trajectories.",
                )
            )
    save_catalog(scenarios)
    return scenarios


def _select_diverse_candidates(
    candidates: list[tuple[tuple[float, float, float], dict, int, int, list[int]]], limit: int
) -> list[tuple[tuple[float, float, float], dict, int, int, list[int]]]:
    high_risk = sorted(candidates, reverse=True, key=lambda item: item[0][1])
    baseline = sorted(candidates, key=lambda item: (item[0][1], -item[0][0], -item[0][2]))
    selected: list[tuple[tuple[float, float, float], dict, int, int, list[int]]] = []
    seen: set[tuple[int, int, int]] = set()

    def add(item: tuple[tuple[float, float, float], dict, int, int, list[int]]) -> None:
        key = (int(item[1]["trackId"]), item[2], item[3])
        if key not in seen and len(selected) < limit:
            selected.append(item)
            seen.add(key)

    for item in high_risk[: max(1, limit // 2)]:
        add(item)
    for item in baseline:
        add(item)
    for item in high_risk:
        add(item)
    return selected


def _load_recording_frames(recording_id: int) -> dict[int, dict[int, dict]]:
    frames: dict[int, dict[int, dict]] = {}
    with _dataset_file(recording_id, "tracks").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames.setdefault(int(row["frame"]), {})[int(row["trackId"])] = row
    return frames


def _score_window_from_frames(
    frames: dict[int, dict[int, dict]], start_frame: int, end_frame: int, ego_track_id: int, limit: int
) -> tuple[tuple[float, float, float], list[int]]:
    participant_counts: dict[int, int] = {}
    ego_speeds: list[float] = []
    for frame in range(start_frame, end_frame + 1):
        for track_id, row in frames.get(frame, {}).items():
            if track_id == ego_track_id:
                ego_speeds.append(_speed(row))
            else:
                participant_counts[track_id] = participant_counts.get(track_id, 0) + 1

    participants = [
        track_id for track_id, _ in sorted(participant_counts.items(), key=lambda item: item[1], reverse=True)[:limit]
    ]
    min_ttc = 99.0
    min_distance = 999.0
    for frame in range(start_frame, end_frame + 1):
        tracks = frames.get(frame, {})
        ego = tracks.get(ego_track_id)
        if not ego:
            continue
        for other_id in participants:
            other = tracks.get(other_id)
            if not other:
                continue
            min_distance = min(min_distance, _distance(ego, other))
            ttc = _ttc(ego, other)
            if ttc is not None:
                min_ttc = min(min_ttc, ttc)

    avg_speed = statistics.mean(ego_speeds) if ego_speeds else 0.0
    risk_score = max(0.0, 20.0 - min_distance) + max(0.0, 5.0 - min_ttc) * 2
    score = (float(len(participants)), risk_score, avg_speed)
    return score, participants


def _participants_for_window(
    recording_id: int, start_frame: int, end_frame: int, ego_track_id: int, limit: int
) -> list[int]:
    seen: dict[int, int] = {}
    for row in _iter_track_rows(recording_id, start_frame, end_frame):
        track_id = int(row["trackId"])
        if track_id == ego_track_id:
            continue
        seen[track_id] = seen.get(track_id, 0) + 1
    return [track_id for track_id, _ in sorted(seen.items(), key=lambda item: item[1], reverse=True)[:limit]]


def run_batch(scenarios: list[Scenario], output_dir: Path = RUN_DIR) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    results = [run_scenario(item) for item in scenarios]
    payload = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summarize_results(results),
        "results": [serialize_result(item) for item in results],
    }
    (output_dir / f"{run_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv_results(results, output_dir / f"{run_id}.csv")
    write_html_report(payload, REPORT_DIR / f"regression_report_{run_id}.html")
    return payload


def run_scenario(scenario: Scenario) -> ScenarioResult:
    meta = _read_meta(scenario.recording_id)
    speed_limit = float(meta["speedLimit"])
    rows_by_frame: dict[int, dict[int, dict]] = {}
    tracked_ids = {scenario.ego_track_id, *scenario.participant_track_ids}
    for row in _iter_track_rows(scenario.recording_id, scenario.start_frame, scenario.end_frame):
        track_id = int(row["trackId"])
        if track_id in tracked_ids:
            rows_by_frame.setdefault(int(row["frame"]), {})[track_id] = row

    distances: list[float] = []
    ttcs: list[float] = []
    speeds: list[float] = []
    accelerations: list[float] = []
    events: list[RiskEvent] = []

    for frame, tracks in sorted(rows_by_frame.items()):
        ego = tracks.get(scenario.ego_track_id)
        if not ego:
            continue
        ego_speed = _speed(ego)
        ego_accel = _accel(ego)
        speeds.append(ego_speed)
        accelerations.append(abs(ego_accel))

        if ego_speed > speed_limit * 1.1:
            events.append(
                RiskEvent(
                    frame=frame,
                    event_type="speeding",
                    severity="medium",
                    ego_track_id=scenario.ego_track_id,
                    other_track_id=None,
                    value=round(ego_speed, 2),
                    threshold=round(speed_limit * 1.1, 2),
                    message="Ego speed exceeds regression threshold.",
                )
            )
        if abs(ego_accel) > 3.5:
            events.append(
                RiskEvent(
                    frame=frame,
                    event_type="harsh_acceleration",
                    severity="medium",
                    ego_track_id=scenario.ego_track_id,
                    other_track_id=None,
                    value=round(abs(ego_accel), 2),
                    threshold=3.5,
                    message="Longitudinal/lateral acceleration spike detected.",
                )
            )

        for other_id in scenario.participant_track_ids:
            other = tracks.get(other_id)
            if not other:
                continue
            distance = _distance(ego, other)
            distances.append(distance)
            ttc = _ttc(ego, other)
            if ttc is not None:
                ttcs.append(ttc)
            if distance < 2.0:
                events.append(
                    RiskEvent(
                        frame=frame,
                        event_type="near_collision",
                        severity="high",
                        ego_track_id=scenario.ego_track_id,
                        other_track_id=other_id,
                        value=round(distance, 2),
                        threshold=2.0,
                        message="Vehicle envelopes are critically close.",
                    )
                )
            elif ttc is not None and ttc < 1.5 and distance < 12:
                events.append(
                    RiskEvent(
                        frame=frame,
                        event_type="low_ttc",
                        severity="high" if ttc < 1.0 else "medium",
                        ego_track_id=scenario.ego_track_id,
                        other_track_id=other_id,
                        value=round(ttc, 2),
                        threshold=1.5,
                        message="Time-to-collision is below safety threshold.",
                    )
                )

    status = "fail" if any(event.severity == "high" for event in events) else "pass"
    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        status=status,
        recording_id=scenario.recording_id,
        frame_range=[scenario.start_frame, scenario.end_frame],
        ego_track_id=scenario.ego_track_id,
        participant_count=len(scenario.participant_track_ids),
        min_distance_m=round(min(distances), 2) if distances else None,
        min_ttc_s=round(min(ttcs), 2) if ttcs else None,
        max_speed_mps=round(max(speeds), 2) if speeds else 0.0,
        max_abs_accel_mps2=round(max(accelerations), 2) if accelerations else 0.0,
        event_count=len(events),
        events=events[:200],
    )


def load_replay_points(scenario: Scenario, every_nth_frame: int = 2) -> list[dict]:
    tracked_ids = {scenario.ego_track_id, *scenario.participant_track_ids}
    points: list[dict] = []
    for row in _iter_track_rows(scenario.recording_id, scenario.start_frame, scenario.end_frame):
        frame = int(row["frame"])
        if (frame - scenario.start_frame) % every_nth_frame != 0:
            continue
        track_id = int(row["trackId"])
        if track_id not in tracked_ids:
            continue
        points.append(
            {
                "frame": frame,
                "track_id": track_id,
                "role": "ego" if track_id == scenario.ego_track_id else "participant",
                "x": round(float(row["xCenter"]), 3),
                "y": round(float(row["yCenter"]), 3),
                "speed": round(_speed(row), 2),
                "heading": round(float(row["heading"]), 2),
                "width": round(float(row["width"]), 3),
                "length": round(float(row["length"]), 3),
            }
        )
    return points


def summarize_results(results: list[ScenarioResult]) -> dict:
    total = len(results)
    failed = sum(1 for item in results if item.status == "fail")
    event_count = sum(item.event_count for item in results)
    min_distances = [item.min_distance_m for item in results if item.min_distance_m is not None]
    return {
        "total": total,
        "passed": total - failed,
        "failed": failed,
        "pass_rate": round((total - failed) / total * 100, 1) if total else 0,
        "event_count": event_count,
        "global_min_distance_m": min(min_distances) if min_distances else None,
        "median_min_distance_m": round(statistics.median(min_distances), 2) if min_distances else None,
    }


def serialize_result(result: ScenarioResult) -> dict:
    data = asdict(result)
    data["events"] = [asdict(event) for event in result.events]
    return data


def write_csv_results(results: list[ScenarioResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario_id",
                "status",
                "recording_id",
                "start_frame",
                "end_frame",
                "ego_track_id",
                "participant_count",
                "min_distance_m",
                "min_ttc_s",
                "max_speed_mps",
                "max_abs_accel_mps2",
                "event_count",
            ],
        )
        writer.writeheader()
        for item in results:
            writer.writerow(
                {
                    "scenario_id": item.scenario_id,
                    "status": item.status,
                    "recording_id": item.recording_id,
                    "start_frame": item.frame_range[0],
                    "end_frame": item.frame_range[1],
                    "ego_track_id": item.ego_track_id,
                    "participant_count": item.participant_count,
                    "min_distance_m": item.min_distance_m,
                    "min_ttc_s": item.min_ttc_s,
                    "max_speed_mps": item.max_speed_mps,
                    "max_abs_accel_mps2": item.max_abs_accel_mps2,
                    "event_count": item.event_count,
                }
            )


def write_html_report(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = payload["results"]
    bars = "".join(
        f"<div class='bar {'fail' if r['status'] == 'fail' else 'pass'}' style='height:{max(8, r['event_count'] * 3)}px' title='{r['scenario_id']}: {r['event_count']} events'></div>"
        for r in rows
    )
    table_rows = "".join(
        f"<tr><td>{r['scenario_id']}</td><td>{r['status']}</td><td>{r['min_distance_m']}</td><td>{r['min_ttc_s']}</td><td>{r['max_speed_mps']}</td><td>{r['event_count']}</td></tr>"
        for r in rows
    )
    summary = payload["summary"]
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Autonomous Driving Regression Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #17212b; background: #f6f8fb; }}
    h1 {{ margin-bottom: 6px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 24px 0; }}
    .metric {{ background: white; border: 1px solid #d8dee8; border-radius: 8px; padding: 16px; }}
    .value {{ font-size: 26px; font-weight: 700; }}
    .chart {{ height: 160px; display: flex; align-items: end; gap: 6px; background: white; border: 1px solid #d8dee8; border-radius: 8px; padding: 16px; }}
    .bar {{ width: 18px; border-radius: 4px 4px 0 0; }}
    .pass {{ background: #2f9e6d; }}
    .fail {{ background: #d64545; }}
    table {{ width: 100%; border-collapse: collapse; background: white; margin-top: 24px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e4e8ef; text-align: left; }}
  </style>
</head>
<body>
  <h1>自动驾驶仿真场景批量回归报告</h1>
  <div>Run ID: {payload['run_id']} · Generated at: {payload['generated_at']}</div>
  <section class="metrics">
    <div class="metric"><div>总场景</div><div class="value">{summary['total']}</div></div>
    <div class="metric"><div>通过率</div><div class="value">{summary['pass_rate']}%</div></div>
    <div class="metric"><div>失败场景</div><div class="value">{summary['failed']}</div></div>
    <div class="metric"><div>风险事件</div><div class="value">{summary['event_count']}</div></div>
    <div class="metric"><div>全局最近距离</div><div class="value">{summary['global_min_distance_m']} m</div></div>
  </section>
  <h2>风险事件分布</h2>
  <div class="chart">{bars}</div>
  <h2>场景明细</h2>
  <table>
    <thead><tr><th>场景</th><th>状态</th><th>最近距离(m)</th><th>最小TTC(s)</th><th>最高速度(m/s)</th><th>事件数</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</body>
</html>"""
    path.write_text(html, encoding="utf-8")


def _speed(row: dict) -> float:
    return math.hypot(float(row["xVelocity"]), float(row["yVelocity"]))


def _accel(row: dict) -> float:
    return math.hypot(float(row["xAcceleration"]), float(row["yAcceleration"]))


def _distance(a: dict, b: dict) -> float:
    return math.hypot(float(a["xCenter"]) - float(b["xCenter"]), float(a["yCenter"]) - float(b["yCenter"]))


def _ttc(a: dict, b: dict) -> float | None:
    rx = float(b["xCenter"]) - float(a["xCenter"])
    ry = float(b["yCenter"]) - float(a["yCenter"])
    rvx = float(b["xVelocity"]) - float(a["xVelocity"])
    rvy = float(b["yVelocity"]) - float(a["yVelocity"])
    distance = math.hypot(rx, ry)
    if distance < 0.01:
        return 0.0
    closing_speed = -((rx * rvx + ry * rvy) / distance)
    if closing_speed <= 0:
        return None
    return distance / closing_speed


def main() -> None:
    parser = argparse.ArgumentParser(description="Scenario management and batch regression runner.")
    parser.add_argument("command", choices=["generate", "run", "summary"])
    parser.add_argument("--max-recordings", type=int, default=6)
    parser.add_argument("--scenarios-per-recording", type=int, default=4)
    args = parser.parse_args()

    if args.command == "generate":
        scenarios = generate_scenarios(args.max_recordings, args.scenarios_per_recording)
        print(f"generated {len(scenarios)} scenarios -> {CATALOG_PATH}")
    elif args.command == "run":
        scenarios = load_catalog() or generate_scenarios(args.max_recordings, args.scenarios_per_recording)
        payload = run_batch(scenarios)
        print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    else:
        scenarios = load_catalog()
        print(json.dumps({"scenario_count": len(scenarios), "catalog": str(CATALOG_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
