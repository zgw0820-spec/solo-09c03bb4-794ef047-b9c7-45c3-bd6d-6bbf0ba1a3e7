"""站端客户端：样本不出站，本地训练后只上报权重。

关键约束（轮次正确性）：
* 新上报以**实际下载到的起始权重所属轮次**为准提交——轮次号只取下载
  响应头 ``X-Round-No``（平台给出的权威值），不再另行查询“当前轮”，
  因此平台在下载与上报之间封轮，也不会把上报错投到下一轮（平台按
  错轮退回，客户端提示操作员重新下载最新起始权重）。
* ``--round N``：下载**第 N 轮**起始权重，并向第 N 轮上报。
* ``--resend``：只重传本地留存的权重原文，使用**原轮次、原文件、
  原样本数**（均以本地随文件留存的元数据为准），绝不跟随当前轮。
* 同站同修订的文件按轮次分目录留存：
  ``<out>/round_<轮次>/<站号>_r<修订>.npz``（+ 同名 ``.json`` 元数据）。
* 可重传的本地文件有多笔且未用 ``--round`` 指定轮次时，列出候选请
  操作员选择；旧文件没有轮次归属信息时提示并停发。
* 原轮已封且本地没有回执时，先查该轮历史上报，按“站号 + 修订号 +
  文件哈希 + 样本数”核实平台是否已接纳；查询失败则提示暂无法确认并停发。

仅依赖标准库 + numpy，便于部署到泵站工控机：
    python examples/station_client.py --base-url http://localhost:8000 \\
        --station PS-01 --data examples/data/PS-01_inspection.csv --revision 1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 让脚本在 examples/ 下直接运行时能导入 app.model
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.model import STRUCTURE_KEY, fit_local, parse_weights  # noqa: E402


# --------------------------------------------------------------------- 辅助
def load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    X = np.array([[float(r[k]) for k in
                   ("vibration_rms", "vibration_peak", "rpm", "bearing_temp")]
                  for r in rows])
    y = np.array([float(r["y_next"]) for r in rows])
    return X, y


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def http_get(url: str) -> tuple[bytes, dict[str, str]]:
    """GET 请求，返回 (响应体, 响应头)。失败抛 :class:`urllib.error.HTTPError`。"""
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read(), dict(resp.headers.items())


def http_post_files(url: str, fields: dict[str, str], file_field: str,
                    filename: str, blob: bytes) -> tuple[int, dict]:
    boundary = "----fedboundary" + uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; "
                     f"name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        .encode())
    parts.append(blob)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())
    except urllib.error.URLError as exc:
        raise NetworkError(f"无法连接平台 {url}：{exc.reason}") from exc


class NetworkError(Exception):
    """平台不可达或响应无法解析（此时一律停发，避免错投）。"""


# --------------------------------------------------------------------- 本地留存
@dataclass(frozen=True)
class LocalWeight:
    """本地留存的一笔权重（按轮次分目录）。"""

    round_no: int
    station_id: str
    revision: int
    sample_count: int
    weight_path: Path
    meta_path: Path
    weight_sha256: str


def round_dir(out: Path, round_no: int) -> Path:
    return out / f"round_{round_no}"


def weight_file_path(out: Path, round_no: int, station: str,
                     revision: int) -> Path:
    return round_dir(out, round_no) / f"{station}_r{revision}.npz"


def load_local_weight(weight_path: Path) -> LocalWeight:
    """读取并完整校验一笔本地权重及其元数据。

    元数据缺少轮次归属（旧版客户端产物）时返回 ``None``，由调用方提示停发。
    """
    meta_path = weight_path.with_suffix(".json")
    if not meta_path.exists():
        raise ValueError(f"权重 {weight_path.name} 缺少配套元数据 {meta_path.name}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"元数据 {meta_path} 无法读取: {exc}") from exc

    missing = [k for k in ("round_no", "station", "revision", "sample_count")
               if k not in meta]
    if missing:
        # 旧版元数据没有 round_no：归属不明，不能猜轮次重发
        return None  # type: ignore[return-value]
    try:
        round_no = int(meta["round_no"])
        station = str(meta["station"])
        revision = int(meta["revision"])
        sample_count = int(meta["sample_count"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"元数据 {meta_path} 字段非法: {exc}") from exc
    if round_no < 1 or revision < 1 or sample_count < 1:
        raise ValueError(f"元数据 {meta_path} 存在非正整数轮次/修订/样本数")

    blob = weight_path.read_bytes()
    digest = sha256_hex(blob)
    # 结构复核：坏文件不允许外发
    parse_weights(blob)
    return LocalWeight(
        round_no=round_no, station_id=station, revision=revision,
        sample_count=sample_count, weight_path=weight_path,
        meta_path=meta_path, weight_sha256=digest)


def discover_resend_candidates(out: Path, station: str,
                               revision: int) -> tuple[list[LocalWeight],
                                                       list[Path]]:
    """枚举同站同修订的全部本地权重。

    新版按轮次目录留存（``round_<n>/``）；兼容旧版平铺产物，后者因元数据
    无轮次归属而列入 ``unknown``。

    :returns: (可识别轮次的候选列表（轮次升序）, 归属不明的旧文件列表)
    """
    candidates: list[LocalWeight] = []
    unknown: list[Path] = []
    name = f"{station}_r{revision}.npz"

    # 新版：按轮次目录
    for rd in sorted(out.glob("round_*"),
                     key=lambda p: int(p.name.split("_", 1)[1])
                     if p.name.split("_", 1)[1].isdigit() else 0):
        wp = rd / name
        if wp.exists():
            item = load_local_weight(wp)
            if item is None:
                unknown.append(wp)
            else:
                candidates.append(item)

    # 旧版：平铺在 out 根目录
    legacy = out / name
    if legacy.exists() and legacy not in (c.weight_path for c in candidates):
        item = load_local_weight(legacy)
        if item is None:
            unknown.append(legacy)
        else:
            candidates.append(item)

    candidates.sort(key=lambda c: c.round_no)
    return candidates, unknown


def choose_candidate(candidates: list[LocalWeight],
                     requested_round: int | None) -> LocalWeight | None:
    """按 --round 过滤；多笔且未指定轮次时请操作员选择。"""
    if requested_round is not None:
        matched = [c for c in candidates if c.round_no == requested_round]
        if not matched:
            print(f"[错误] 本地没有第 {requested_round} 轮的可重传文件，"
                  f"现有候选轮次：{[c.round_no for c in candidates]}")
            return None
        return matched[0]

    if len(candidates) == 1:
        return candidates[0]

    print("[站端] 找到多笔同站同修订、分属不同轮次的本地权重，请选择重传轮次：")
    for idx, c in enumerate(candidates, start=1):
        print(f"  {idx}) 第 {c.round_no} 轮 · {c.weight_path.name} "
              f"（样本数 {c.sample_count}，sha256 {c.weight_sha256[:12]}…）")
    if not sys.stdin.isatty():
        print("[错误] 当前为非交互环境且未指定 --round，无法请操作员选择，停发。")
        return None
    try:
        raw = input(f"请输入序号 1-{len(candidates)}（其他输入取消）: ").strip()
    except EOFError:
        print("\n[错误] 未收到选择输入，取消重传。")
        return None
    if not raw.isdigit() or not (1 <= int(raw) <= len(candidates)):
        print("[站端] 已取消重传。")
        return None
    return candidates[int(raw) - 1]


# --------------------------------------------------------------------- 平台交互
def download_starting_weights(base_url: str,
                              round_no: int | None) -> tuple[bytes, int]:
    """下载起始权重并确认其所属轮次。

    ``round_no`` 给定时下载指定轮（``/api/rounds/{n}/weights``），否则下载
    当前开放轮。轮次号一律以响应头 ``X-Round-No`` 为准。
    """
    if round_no is None:
        url = f"{base_url}/api/rounds/current/weights"
        label = "当前开放轮"
    else:
        url = f"{base_url}/api/rounds/{round_no}/weights"
        label = f"第 {round_no} 轮"
    try:
        blob, headers = http_get(url)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read().decode()).get("detail", "")
        except Exception:
            pass
        raise NetworkError(f"下载{label}起始权重失败（HTTP {exc.code}）：{detail}") \
            from exc
    except urllib.error.URLError as exc:
        raise NetworkError(f"下载{label}起始权重失败，平台不可达：{exc.reason}") \
            from exc

    header_round = headers.get("X-Round-No") or headers.get("x-round-no")
    if not header_round or not header_round.isdigit():
        raise NetworkError("起始权重响应缺少 X-Round-No 头，无法确认所属轮次，停发")
    actual_round = int(header_round)
    if round_no is not None and actual_round != round_no:
        raise NetworkError(
            f"平台返回的起始权重属于第 {actual_round} 轮，与请求的第 {round_no} "
            "轮不一致，停发以免错轮")
    return blob, actual_round


def fetch_round_status(base_url: str, round_no: int) -> dict:
    """查询某轮历史上报。查询失败抛 :class:`NetworkError`。"""
    try:
        blob, _ = http_get(f"{base_url}/api/rounds/{round_no}/reports")
    except urllib.error.HTTPError as exc:
        raise NetworkError(
            f"查询第 {round_no} 轮历史上报失败（HTTP {exc.code}），暂无法确认") \
            from exc
    except urllib.error.URLError as exc:
        raise NetworkError(
            f"查询第 {round_no} 轮历史上报失败，平台不可达：{exc.reason}，"
            "暂无法确认") from exc
    try:
        return json.loads(blob.decode())
    except json.JSONDecodeError as exc:
        raise NetworkError("平台历史上报响应无法解析，暂无法确认") from exc


def fetch_current_round(base_url: str) -> int:
    try:
        blob, _ = http_get(f"{base_url}/api/state")
        return int(json.loads(blob.decode())["current_round"])
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError,
            ValueError, json.JSONDecodeError) as exc:
        raise NetworkError(f"查询平台当前轮次失败，暂无法确认: {exc}") from exc


def history_has_match(history: dict, item: LocalWeight) -> dict | None:
    """在某轮历史上报中按 站号+修订号+文件哈希+样本数 核实是否已接纳。"""
    for rep in history.get("reports", []):
        if (rep.get("station_id") == item.station_id
                and rep.get("revision") == item.revision
                and rep.get("weight_sha256") == item.weight_sha256
                and rep.get("sample_count") == item.sample_count):
            return rep
    return None


def verify_before_resend(base_url: str, item: LocalWeight) -> tuple[bool, str]:
    """重传前的轮次核实。

    :returns: (是否允许发送 POST, 说明)。不允许发送时说明里给出核实结论。
    """
    current_round = fetch_current_round(base_url)
    if item.round_no > current_round:
        return False, (f"本地文件归属第 {item.round_no} 轮，但平台当前仅开放第 "
                       f"{current_round} 轮，轮次异常，停发请人工核对")
    if item.round_no == current_round:
        # 原轮仍开放：直接走正常上报，平台自身具备幂等/冲突校验
        return True, f"第 {item.round_no} 轮仍开放，按原轮次原样重传"

    # 原轮已封：本地无回执，先查该轮历史上报核实，绝不向新轮重发旧文件
    history = fetch_round_status(base_url, item.round_no)
    matched = history_has_match(history, item)
    if matched is not None:
        return False, (
            f"第 {item.round_no} 轮已封；该轮历史上报中已找到完全匹配的记录"
            f"（站号 {item.station_id}、修订 {item.revision}、样本数 "
            f"{item.sample_count}、sha256 {item.weight_sha256[:12]}…，"
            f"状态 {matched.get('status')}），平台此前已接纳，无需重传")
    return False, (
        f"第 {item.round_no} 轮已封且历史上报中没有匹配记录，旧文件无法再补入"
        "该轮；停发。请联系平台管理员核对，或下载当前轮起始权重后重新训练上报")


def post_report(base_url: str, round_no: int, station: str, revision: int,
                sample_count: int, filename: str, blob: bytes) -> tuple[int, str]:
    """执行上报并打印结果，返回 (进程退出码, 退回原因码或空串)。"""
    try:
        status, body = http_post_files(
            f"{base_url}/api/rounds/{round_no}/reports",
            fields={"station_id": station, "revision": str(revision),
                    "sample_count": str(sample_count)},
            file_field="weights", filename=filename, blob=blob)
    except NetworkError as exc:
        print(f"[错误] {exc}；本地权重已留存，网络恢复后可用 --resend 按原轮次重传")
        return 1, "network_error"
    if 200 <= status < 300:
        print(f"[平台] 上报成功 ({status})：{body['message']}，动作={body['action']}")
        return 0, ""

    detail = body.get("detail", body)
    reason = detail.get("reason", "") if isinstance(detail, dict) else ""
    message = detail.get("message", detail) if isinstance(detail, dict) else detail
    if reason == "wrong_round":
        print(f"[平台] 上报被退回 ({status}, reason=wrong_round)：{message}")
        print("[站端] 起始权重所属轮次已在下载后封轮。请勿改投其他轮次；"
              "请重新下载当前轮起始权重、重新训练后再上报。")
    else:
        print(f"[平台] 上报被退回 ({status})：{message}")
    return 1, reason


# --------------------------------------------------------------------- 主流程
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="泵站本地训练与权重上报客户端")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--station", required=True, help="站号，如 PS-01")
    ap.add_argument("--data", type=Path, help="本站巡检 CSV（留站）；重传时可省略")
    ap.add_argument("--revision", type=int, default=1, help="修订号，更正时递增")
    ap.add_argument("--round", type=int, default=None,
                    help="指定轮次号：下载该轮起始权重并向该轮上报；"
                         "重传时按该轮筛选本地文件")
    ap.add_argument("--resend", action="store_true",
                    help="按原轮次/原文件/原样本数重传本地已留存权重（不重新训练）")
    ap.add_argument("--ridge", type=float, default=1e-3,
                    help="岭回归正则系数；更正时可调大/调小以产生不同本地权重")
    ap.add_argument("--out", default=Path(__file__).parent / "local_weights",
                    type=Path, help="站端本地权重输出目录（不上传样本）")
    return ap


def run_resend(args: argparse.Namespace) -> int:
    candidates, unknown = discover_resend_candidates(
        args.out, args.station, args.revision)
    for wp in unknown:
        print(f"[警告] 旧文件 {wp} 缺少轮次归属信息（旧版客户端产物），"
              "不能确定应发往哪一轮，已跳过。请重新训练生成带轮次记录的文件。")

    if not candidates:
        if unknown:
            print("[错误] 仅找到归属不明的旧文件，无法确定原轮次，停发。")
        else:
            print(f"[错误] 在 {args.out} 下找不到站 {args.station} 修订 "
                  f"{args.revision} 的本地权重，请先正常训练一次")
        return 2

    item = choose_candidate(candidates, args.round)
    if item is None:
        return 2

    blob = item.weight_path.read_bytes()
    digest = sha256_hex(blob)
    if digest != item.weight_sha256:  # 防御：读盘后再核一次
        print("[错误] 权重文件读取后哈希不一致，文件可能已损坏，停发")
        return 2
    print(f"[站端] 原样重传 {item.weight_path}（第 {item.round_no} 轮，"
          f"sha256 {digest[:12]}…，样本数 {item.sample_count}）")

    # 重传同样先下载起始权重核对结构（按原轮次下载），结构不符则不外发
    try:
        start_blob, start_round = download_starting_weights(
            args.base_url, item.round_no)
    except NetworkError as exc:
        print(f"[错误] {exc}")
        return 2
    parse_weights(start_blob)
    if start_round != item.round_no:
        print(f"[错误] 起始权重轮次（{start_round}）与本地文件归属轮次"
              f"（{item.round_no}）不一致，停发")
        return 2
    print(f"[站端] 第 {item.round_no} 轮起始权重结构校验通过: {STRUCTURE_KEY}")

    try:
        allowed, note = verify_before_resend(args.base_url, item)
    except NetworkError as exc:
        print(f"[错误] {exc}；平台状态暂无法确认，为避免重复或错投，本次停发，"
              "请稍后重试核实。")
        return 1
    print(f"[站端] {note}")
    if not allowed:
        return 0 if "已接纳" in note else 1

    code, reason = post_report(args.base_url, item.round_no, item.station_id,
                               item.revision, item.sample_count,
                               item.weight_path.name, blob)
    if reason == "wrong_round":
        # 竞态尾巴：核实通过后、POST 到达前该轮恰好被封。按需求再查一次
        # 该轮历史上报，按站号/修订号/文件哈希/样本数核实是否已被接纳。
        try:
            history = fetch_round_status(args.base_url, item.round_no)
        except NetworkError as exc:
            print(f"[错误] {exc}，暂无法确认平台是否已接纳，请稍后用 --resend 重试")
            return 1
        matched = history_has_match(history, item)
        if matched is not None:
            print(f"[站端] 复查第 {item.round_no} 轮历史上报：发现完全匹配记录"
                  f"（状态 {matched.get('status')}），平台已接纳，无需再发。")
            return 0
        print(f"[站端] 复查第 {item.round_no} 轮历史上报：无匹配记录，该轮已封，"
              "旧文件无法补入，停发。请下载当前轮起始权重重新训练。")
        return 1
    return code


def run_fresh(args: argparse.Namespace) -> int:
    if args.data is None:
        print("[错误] 正常训练上报必须提供 --data（巡检 CSV 路径）")
        return 2

    # 1. 下载起始权重：轮次以响应头 X-Round-No 为唯一权威来源。
    #    --round 指定时下载该轮起始权重；不指定时下载当前开放轮。
    try:
        start_blob, target_round = download_starting_weights(
            args.base_url, args.round)
    except NetworkError as exc:
        print(f"[错误] {exc}")
        return 2
    start = parse_weights(start_blob)
    print(f"[站端] 下载到第 {target_round} 轮起始权重，结构校验通过: "
          f"{STRUCTURE_KEY}, b={start.b:.4f}")

    # 2. 本地训练（样本不出站），文件按轮次分目录留存
    X, y = load_csv(args.data)
    weights = fit_local(X, y, ridge=args.ridge)
    blob = weights.to_npz_bytes()
    digest = sha256_hex(blob)

    out_dir = round_dir(args.out, target_round)
    out_dir.mkdir(parents=True, exist_ok=True)
    weight_path = weight_file_path(args.out, target_round,
                                   args.station, args.revision)
    if weight_path.exists():
        old_digest = sha256_hex(weight_path.read_bytes())
        if old_digest != digest:
            print(f"[错误] {weight_path} 已存在且内容不同（同站同修订号冲突）。"
                  "更正请递增 --revision；原样重传请使用 --resend。停发以免"
                  "在平台触发 revision_conflict。")
            return 2
        print(f"[站端] 本地已存在内容完全相同的文件，直接复用：{weight_path}")
    else:
        weight_path.write_bytes(blob)

    meta_path = weight_path.with_suffix(".json")
    meta = {
        "round_no": target_round,
        "station": args.station,
        "revision": args.revision,
        "sample_count": len(y),
        "structure": STRUCTURE_KEY,
        "ridge": args.ridge,
        "weight_sha256": digest,
        "weights": weights.as_dict(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"[站端] 本地训练完成：{len(y)} 条样本（ridge={args.ridge}），"
          f"权重按轮次留存 {weight_path}")

    # 3. 按实际下载的起始权重所属轮次上报（不再查询/跟随“当前轮”）
    code, _ = post_report(args.base_url, target_round, args.station,
                          args.revision, len(y), weight_path.name, blob)
    return code


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        if args.resend:
            return run_resend(args)
        return run_fresh(args)
    except NetworkError as exc:
        print(f"[错误] {exc}，停发。")
        return 1
    except (OSError, ValueError) as exc:
        # 本地文件/权重问题：不做任何外发
        print(f"[错误] 本地处理失败，已停发: {exc}")
        return 2


if __name__ == "__main__" and __package__ is None:
    sys.exit(main())
