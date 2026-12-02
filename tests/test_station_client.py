"""站端客户端轮次正确性测试（真实 uvicorn 进程内 HTTP，非 TestClient 打桩）。

覆盖修复点：
1. 新上报按“实际下载的起始权重所属轮次”（X-Round-No）提交，平台封轮交错
   时不会错投下一轮，而是被 wrong_round 退回且本地留存仍可按原轮重传；
2. --round N 下载第 N 轮起始权重并向第 N 轮上报；
3. --resend 使用原轮次、原文件、原样本数；同站同修订文件按轮次分目录留存；
4. 多笔可重传且未指定轮次 → 请操作员选轮（非交互环境取消）；
5. 归属不明的旧文件 → 提示并停发；
6. 原轮已封且无回执 → 查该轮历史上报按 站号/修订/文件哈希/样本数 核实；
7. 查询失败 → 提示暂无法确认并停发。
"""

from __future__ import annotations

import contextlib
import importlib.util
import socket
import sys
from pathlib import Path

import numpy as np
import pytest
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import create_app  # noqa: E402
from app.model import fit_local  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "station_client", ROOT / "examples" / "station_client.py")
station_client = importlib.util.module_from_spec(_spec)
sys.modules["station_client"] = station_client
_spec.loader.exec_module(station_client)


# --------------------------------------------------------------------- 夹具
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_csv(path: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = X @ np.array([0.4, 0.2, 0.1, 0.05]) + 0.3 + rng.normal(0, 0.1, n)
    with path.open("w", newline="", encoding="utf-8") as fh:
        fh.write("vibration_rms,vibration_peak,rpm,bearing_temp,y_next\n")
        for row_x, yv in zip(X, y):
            fh.write(",".join(f"{v:.6f}" for v in row_x) + f",{yv:.6f}\n")


@pytest.fixture()
def live_server(tmp_path):
    """真实 uvicorn 服务（后台线程），返回 base_url 与 Store 句柄。"""
    app = create_app(db_path=tmp_path / "fed.db",
                     weights_dir=tmp_path / "weights")
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port,
                            log_level="warning", lifespan="off")
    server = uvicorn.Server(config)
    thread = __import__("threading").Thread(
        target=server.run, kwargs={"sockets": None}, daemon=True)
    thread.start()
    # 等端口真正可连
    for _ in range(100):
        with contextlib.suppress(OSError):
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        __import__("time").sleep(0.1)
    base_url = f"http://127.0.0.1:{port}"
    yield base_url, app.state.store
    server.should_exit = True
    thread.join(timeout=5)
    app.state.store.close()


@pytest.fixture()
def station_dirs(tmp_path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "local_weights"
    data_dir.mkdir()
    csvs = {}
    for sid, n in (("PS-01", 40), ("PS-02", 60)):
        p = data_dir / f"{sid}.csv"
        _make_csv(p, n, seed=hash(sid) % 10000)
        csvs[sid] = p
    return csvs, out_dir


def run_client(base_url, station, out_dir, data=None, revision=1,
               round_no=None, resend=False, stdin_text=None, tty=False):
    argv = ["--base-url", base_url, "--station", station,
            "--revision", str(revision), "--out", str(out_dir)]
    if data is not None:
        argv += ["--data", str(data)]
    if round_no is not None:
        argv += ["--round", str(round_no)]
    if resend:
        argv.append("--resend")
    import io
    import contextlib as ctx

    class TTYStringIO(io.StringIO):
        def isatty(self):
            return True

    buf = io.StringIO()
    inp = TTYStringIO(stdin_text or "") if tty else io.StringIO(stdin_text or "")
    old_stdin = sys.stdin
    sys.stdin = inp
    try:
        with ctx.redirect_stdout(buf):
            code = station_client.main(argv)
    finally:
        sys.stdin = old_stdin
    return code, buf.getvalue()


def publish(store):
    store.publish_round()


# --------------------------------------------------------------------- 测试
def test_c01_fresh_report_uses_downloaded_round_and_files_kept_per_round(
        live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs

    code, out = run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    assert code == 0, out
    assert "第 1 轮起始权重" in out and "动作=created" in out

    # 文件按轮次目录留存，元数据记录轮次/哈希/样本数
    wp = out_dir / "round_1" / "PS-01_r1.npz"
    mp = wp.with_suffix(".json")
    assert wp.exists() and mp.exists()
    meta = __import__("json").loads(mp.read_text(encoding="utf-8"))
    assert meta["round_no"] == 1 and meta["station"] == "PS-01"
    assert meta["revision"] == 1 and meta["sample_count"] == 40
    assert meta["weight_sha256"] == station_client.sha256_hex(wp.read_bytes())

    reports = store.list_reports(1)
    assert len(reports) == 1 and reports[0].station_id == "PS-01"


def test_c02_round_flag_downloads_that_round_weights(live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    # 先凑两站发布，进入第 2 轮
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])
    publish(store)
    assert store.current_round().round_no == 2

    # --round 1：下载第 1 轮起始权重并向第 1 轮上报 → wrong_round（旧轮已封），
    # 但证明客户端用的是指定轮而非当前轮，且没有错投第 2 轮
    code, out = run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"],
                           revision=2, round_no=1)
    assert code == 1, out
    assert "wrong_round" in out
    # 本地文件按其下载到的轮次（第 1 轮）留存
    assert (out_dir / "round_1" / "PS-01_r2.npz").exists()
    assert store.list_reports(2) == []  # 没有错投到新轮

    # 不指定 --round：跟随当前轮（第 2 轮）
    code, out = run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"],
                           revision=3)
    assert code == 0 and "第 2 轮起始权重" in out
    assert (out_dir / "round_2" / "PS-01_r3.npz").exists()


def test_c03_resend_uses_original_round_file_and_sample_count(
        live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])
    publish(store)  # 进入第 2 轮
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"], revision=2)
    # 此时本地有 round_1/PS-01_r1 与 round_2/PS-01_r2 两笔不同轮次文件

    # 重传第 1 轮的旧文件：当前轮已是 2，但必须发回第 1 轮逻辑核实，
    # 不能发到第 2 轮
    code, out = run_client(base_url, "PS-01", out_dir, revision=1,
                           resend=True, round_no=1)
    assert "第 1 轮已封" in out
    assert "已接纳" in out and code == 0, out
    # 第 2 轮没有混入旧文件
    assert all(r.station_id != "PS-01" or r.revision != 1
               for r in store.list_reports(2))


def test_c04_resend_open_round_is_idempotent_duplicate(live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    code, out = run_client(base_url, "PS-01", out_dir, revision=1, resend=True)
    assert code == 0, out
    assert "动作=duplicate" in out
    assert len(store.list_reports(1)) == 1  # 仍只计一次


def test_c05_sealed_round_resend_verifies_history_absent_and_stops(
        live_server, station_dirs):
    """平台没有该上报记录（上报在封轮前丢了/没送达）→ 核实无匹配，停发。"""
    base_url, store = live_server
    csvs, out_dir = station_dirs
    # 两个“已送达”的站凑齐发布门槛；PS-01 只在本地留存、平台无记录
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])
    extra_csv = out_dir.parent / "data" / "PS-03.csv"
    _make_csv(extra_csv, 30, seed=303)
    run_client(base_url, "PS-03", out_dir, data=extra_csv)

    # PS-01 仅本地训练留存，模拟“从未送达平台”
    X, y = station_client.load_csv(csvs["PS-01"])
    blob = fit_local(X, y).to_npz_bytes()
    rdir = out_dir / "round_1"
    rdir.mkdir(parents=True, exist_ok=True)
    wp = rdir / "PS-01_r1.npz"
    wp.write_bytes(blob)
    import json
    wp.with_suffix(".json").write_text(json.dumps({
        "round_no": 1, "station": "PS-01", "revision": 1,
        "sample_count": len(y), "structure": "vib-linreg-v1",
        "weight_sha256": station_client.sha256_hex(blob)}, ensure_ascii=False))

    publish(store)  # PS-02、PS-03 两站达标，第 1 轮封存
    assert store.current_round().round_no == 2

    code, out = run_client(base_url, "PS-01", out_dir, revision=1,
                           resend=True, round_no=1)
    assert code == 1, out
    assert "历史上报中没有匹配记录" in out
    assert "停发" in out
    # 没有向任何轮次产生新上报
    assert store.list_reports(2) == []


def test_c06_multiple_candidates_without_round_asks_operator(
        live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])
    publish(store)
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"], revision=1)
    # 现在 round_1/PS-01_r1 与 round_2/PS-01_r1 两笔，未指定 --round

    # 非交互（stdin 非 tty，且输入 EOF）→ 列出候选并取消
    code, out = run_client(base_url, "PS-01", out_dir, revision=1, resend=True)
    assert code == 2, out
    assert "请选择重传轮次" in out and "非交互环境" in out

    # 操作员选 1（选已封的第 1 轮 → 走历史核实）
    code, out = run_client(base_url, "PS-01", out_dir, revision=1,
                           resend=True, stdin_text="1\n", tty=True)
    assert code == 0 and "已接纳" in out, out


def test_c07_legacy_file_without_round_is_unknown_and_stops(
        live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    out_dir.mkdir(parents=True, exist_ok=True)
    # 伪造旧版平铺产物：npz + 无 round_no 的 json
    X, y = station_client.load_csv(csvs["PS-01"])
    blob = fit_local(X, y).to_npz_bytes()
    wp = out_dir / "PS-01_r1.npz"
    wp.write_bytes(blob)
    import json
    wp.with_suffix(".json").write_text(json.dumps({
        "station": "PS-01", "revision": 1, "sample_count": len(y),
        "structure": "vib-linreg-v1"}, ensure_ascii=False))

    code, out = run_client(base_url, "PS-01", out_dir, revision=1, resend=True)
    assert code == 2, out
    assert "缺少轮次归属信息" in out and "停发" in out
    assert store.list_reports(1) == []


def test_c08_query_failure_when_round_sealed_says_unconfirmable(
        live_server, station_dirs, monkeypatch):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])
    publish(store)  # 第 1 轮已封

    def boom(*_a, **_kw):
        raise station_client.NetworkError("模拟平台不可达")

    # state 查询先成功（确认已封），历史上报查询失败
    monkeypatch.setattr(station_client, "fetch_round_status", boom)
    code, out = run_client(base_url, "PS-01", out_dir, revision=1,
                           resend=True, round_no=1)
    assert code == 1, out
    assert "暂无法确认" in out and "停发" in out
    assert store.list_reports(2) == []  # 绝不错投新轮


def test_c09_seal_interleaving_between_download_and_report(
        live_server, station_dirs, monkeypatch):
    """下载起始权重后、上报前平台封轮：客户端仍按下载轮次提交 → wrong_round，
    不会错投新轮；随后 --resend 经历史核实确认接纳状态。"""
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    run_client(base_url, "PS-02", out_dir, data=csvs["PS-02"])

    real_post = station_client.http_post_files

    def seal_then_post(url, *a, **kw):
        if "/reports" in url:
            publish(store)  # 在上报到达前封轮（第 2 轮开放）
        return real_post(url, *a, **kw)

    monkeypatch.setattr(station_client, "http_post_files", seal_then_post)
    code, out = run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"],
                           revision=3)
    assert code == 1, out
    assert "wrong_round" in out and "重新下载当前轮起始权重" in out
    # 文件按下载到的第 1 轮留存，且第 2 轮没有混入
    assert (out_dir / "round_1" / "PS-01_r3.npz").exists()
    assert store.list_reports(2) == []

    monkeypatch.undo()
    # 该文件平台并未接纳（封轮后才到），resend 核实 → 无匹配、停发
    code, out = run_client(base_url, "PS-01", out_dir, revision=3,
                           resend=True, round_no=1)
    assert code == 1 and "没有匹配记录" in out, out


def test_c10_resend_round_not_found_locally(live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])
    code, out = run_client(base_url, "PS-01", out_dir, revision=1,
                           resend=True, round_no=9)
    assert code == 2, out
    assert "本地没有第 9 轮" in out


def test_c11_same_revision_different_content_refuses_to_overwrite(
        live_server, station_dirs):
    base_url, store = live_server
    csvs, out_dir = station_dirs
    assert run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"])[0] == 0
    # 用不同 ridge 生成不同权重，但沿用同修订号与同轮目录
    code, out = run_client(base_url, "PS-01", out_dir, data=csvs["PS-01"],
                           revision=1)
    # ridge 默认相同 → 内容一致，应复用并 duplicate
    assert code == 0 and "复用" in out, out

    # 改 ridge 产生异文，同站同修订同轮 → 本地拦截停发
    argv = ["--base-url", base_url, "--station", "PS-01",
            "--data", str(csvs["PS-01"]), "--revision", "1",
            "--ridge", "9.9", "--out", str(out_dir)]
    import io
    import contextlib as ctx
    buf = io.StringIO()
    with ctx.redirect_stdout(buf):
        code = station_client.main(argv)
    assert code == 2 and "内容不同" in buf.getvalue()
