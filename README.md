# 泵站振动预测模型 · 联合训练平台（联邦轮训）

多座泵站联合训练一套振动预测模型：**巡检样本留在各站，只上报同结构本地权重**。
平台用 FastAPI 提供联训网页，SQLite 持久化轮次与上报，按各站样本数加权平均合并权重。

## 一、业务规则与实现对照

| 规则 | 实现 |
| --- | --- |
| 站点下载本轮起始权重 | `GET /api/rounds/current/weights`（历史轮 `GET /api/rounds/{n}/weights`），返回 `.npz`，响应头带 `X-Round-No` |
| 新上报按**实际下载的起始权重所属轮次**提交 | 客户端只认下载响应头 `X-Round-No`，不再另查“当前轮”；下载与上报之间平台封轮时，上报按原轮到达并被 `wrong_round` 退回，**绝不错投下一轮**，提示重新下载最新起始权重再训练 |
| `--round N` 指定轮次 | 下载**第 N 轮**起始权重（`/api/rounds/{n}/weights`）并向第 N 轮上报；响应头轮次与请求不一致即停发 |
| 重传用原轮次、原文件、原样本数 | `--resend` 以本地随文件留存的元数据（轮次/站号/修订/样本数/SHA-256）为准，不跟随当前轮；同站同修订文件按轮次分目录留存 `local_weights/round_<n>/` |
| 多笔可重传且未指定轮次 | 列出全部候选轮次请操作员选择；非交互环境直接取消停发（退出码 2） |
| 旧文件归属不明 | 旧版平铺产物元数据无 `round_no` 时提示“归属不明”并停发，不猜测轮次 |
| 原轮已封且无回执 | 先查该轮 `GET /api/rounds/{n}/reports` 历史上报，按站号+修订号+文件哈希+样本数核实：已接纳则提示无需重传；无匹配则提示旧文件无法补入并停发；查询失败提示“暂无法确认”并停发 |
| 上报轮次、站号、修订号、样本数、同结构本地权重 | `POST /api/rounds/{round}/reports`，`multipart/form-data` 字段 `station_id/revision/sample_count/weights` |
| 同站取最大修订号 | 新修订接纳后，该站同轮更小修订号自动置 `superseded`；合并只查各站 `MAX(revision)` 的 `accepted` 行 |
| 原样重传只计一次 | 权重按 SHA-256 内容寻址；同站同修订同哈希返回 `200 action=duplicate`，不新增记录；若同时篡改样本数则退回 `duplicate_conflict` |
| 错轮退回 | 上报轮次 ≠ 当前开放轮次 → `409 wrong_round`，写入 `rejections` 表 |
| 同号异文退回 | 同站同修订号但哈希不同 → `409 revision_conflict`，写入 `rejections` 表 |
| 至少两站才可发布 | 发布时最新已接纳站点数 < 2 → `422 insufficient_stations`，不改动任何数据 |
| 合并期间照常接纳更正 | 全局写锁 + 发布事务 `BEGIN IMMEDIATE`；快照在锁内固定，窗口内到达的更正按提交时刻：生效前完成则纳入，生效后获锁则错轮退回（数据不丢） |
| 按生效前各站最新已接纳权重、对应样本数加权平均 | `weighted_average`，快照（站号/修订/样本数/哈希）固化进新轮 `source_summary`，网页可展开查看所用站号与修订 |
| 发布成功即封轮、以新权重开下一轮 | 同一事务内：旧轮置 `sealed`、写 `round_{n+1}/model.npz`、插入开放的新轮 |
| 发布失败保留现行模型和本轮上报，重启可接着上报或重试 | 失败注入点在任何写操作之前；事务失败 ROLLBACK；全部状态在 SQLite + 权重文件，进程重启自动恢复 |

### 模型与权重结构

- 模型：4 维振动特征（振动有效值/峰值/转速/轴承温度）的线性回归 `y = W·x + b`
- 权重文件：NumPy `.npz`，固定键 `structure="vib-linreg-v1"`、`W(4,)`、`b()`
- 上报前严格校验结构键、形状、dtype、有限性，不符一律 `422 bad_weight` 退回并留痕
- 站端本地训练：岭回归闭式解（`app/model.py::fit_local`），样本不出站

### 存储布局

```
/data（compose 命名卷 fed_data）
├── federated.db            # rounds / reports / rejections 三张表（WAL 模式）
└── weights/
    ├── round_1/
    │   ├── model.npz                       # 该轮起始/发布权重的稳定下载路径
    │   ├── initial_<hash12>.npz            # 内容寻址归档
    │   └── station_PS-01_r1_<hash12>.npz   # 各站各修订上报原文
    └── round_2/model.npz ...
```

站端本地留存（样本不出站；同站同修订的文件按轮次分目录，互不覆盖）：

```
examples/local_weights/
├── round_1/
│   ├── PS-01_r1.npz    # 第 1 轮训练得到的本地权重原文
│   └── PS-01_r1.json   # 元数据：round_no/station/revision/sample_count/weight_sha256
└── round_2/
    └── PS-01_r1.npz    # 同站同修订号、不同轮次的文件各自留存
```

## 二、目录结构

```
app/
  model.py                # 模型结构、权重校验、加权平均、站端本地训练
  storage.py              # SQLite 持久化、上报接纳规则、封轮发布事务
  main.py                 # FastAPI 应用与全部 HTTP 接口
  static/index.html       # 联训网页（轮次状态/上报/发布/退回记录/发布来源）
examples/
  generate_sample_data.py # 生成三站巡检样例 CSV（构建镜像时也会执行）
  station_client.py       # 站端客户端：按下载权重所属轮次上报、分轮留存、原轮次重传与历史核实
tests/test_federated.py     # 15 项平台端到端规则测试（含并发交错、失败重试、重启持久化）
tests/test_station_client.py # 11 项站端轮次正确性测试（真实 uvicorn：封轮交错、换轮重传等）
Dockerfile / docker-compose.yml / requirements.txt
```

## 三、启动方式（Docker Compose，带样例）

```bash
docker compose up --build -d
# 网页：http://localhost:8000/
# 健康检查：http://localhost:8000/api/health
```

镜像构建时已生成三站样例数据（`/srv/examples/data/*.csv`）。在容器内模拟各站：

```bash
docker compose exec fed-platform python examples/station_client.py \
  --base-url http://localhost:8000 --station PS-01 \
  --data examples/data/PS-01_inspection.csv --revision 1
docker compose exec fed-platform python examples/station_client.py \
  --base-url http://localhost:8000 --station PS-02 \
  --data examples/data/PS-02_inspection.csv --revision 1
# 指定轮次：下载第 2 轮起始权重并向第 2 轮上报（旧轮已封时会被 wrong_round 退回，不会改投当前轮）
#   --round 2
# 原样重传（幂等）：按本地元数据的原轮次/原文件/原样本数重传，加 --resend
#   封轮后重传会先查该轮历史上报核实是否已接纳，无需操作员猜当前轮
# 同站同修订在多轮各有文件时：--resend 不列 --round 会交互请操作员选轮；
#   非交互环境请显式 --round N
# 更正（修订号递增，可配 --ridge 产生不同权重）：--revision 2 --ridge 0.5
# 网页上点“封轮发布”，或：
curl -X POST http://localhost:8000/api/rounds/current/publish
```

站端轮次正确性要点（本次修复）：

1. **轮次号唯一来源是下载响应头 `X-Round-No`**。客户端不再调用 `/api/state`
   取“当前轮”后再上报，因此“下载起始权重 → 平台封轮 → 上报”的交错不会把
   基于旧起始权重训练的结果错投到新一轮，而是被平台按 `wrong_round` 退回，
   客户端提示重新下载当前轮起始权重再训练。
2. 本地权重按 `local_weights/round_<n>/<站号>_r<修订>.npz` 分轮留存，配套
   `.json` 记录 `round_no/sample_count/weight_sha256`；`--resend` 全部以该
   元数据为准。同站同修订同轮但内容不同的本地文件会被客户端拦截（要求递增
   修订号），避免在平台触发 `revision_conflict`。
3. 重传前若原轮已封，先查该轮历史上报，按 **站号 + 修订号 + 权重 SHA-256 +
   样本数** 四项核实；任何网络/查询失败都按“暂无法确认”停发，宁可重发不成功，
   也不向错误轮次写数据。

失败重试演示（一次性开关，失败后自动复位）：

```bash
docker compose exec fed-platform touch /data/PUBLISH_FAIL_ONCE
curl -X POST http://localhost:8000/api/rounds/current/publish   # 500，现场保留
curl -X POST http://localhost:8000/api/rounds/current/publish   # 重试成功
```

### 不用 Docker 的本地运行

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python examples/generate_sample_data.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## 四、HTTP 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/state` | 当前轮次、全部轮次、本轮上报、各站最新已接纳、退回记录 |
| GET | `/api/rounds/current/weights` | 下载当前轮起始权重 |
| GET | `/api/rounds/{n}/weights` | 下载指定轮权重 |
| GET | `/api/rounds/{n}/reports` | 某轮全部上报与最新已接纳视图 |
| POST | `/api/rounds/{n}/reports` | 站点上报（表单 + `.npz` 文件） |
| POST | `/api/rounds/current/publish` | 封轮发布（不足两站/失败注入均保留现场） |
| GET | `/api/health` | 健康检查 |

退回响应统一形如 `4xx {"detail":{"reason":"wrong_round|revision_conflict|...","message":"..."}}`。

## 五、实测记录

> 交付环境无 Docker 守护进程，Dockerfile/Compose 已完整提供；以下用本机
> Python 3.11 + uvicorn **真实进程 + 真实 socket** 实测（站端测试在后台
> 线程起 uvicorn，非 TestClient 打桩），平台规则测试用 FastAPI TestClient。

### 自动化测试（`pytest tests/`，26 项全部通过）

平台规则 15 项（`tests/test_federated.py`，原有，未回归）：

1. 起始权重下载、结构键与形状校验；
2. 异结构权重 `422 bad_weight` 退回并留痕；
3. 同站修订号覆盖：旧修订 `superseded`，最大修订号生效；同号异文 `409`；
4. 原样重连幂等（连续两次均 `duplicate`，库中仅 1 条）；改样本数则 `409`；
5. 错轮上报 `409 wrong_round` 留痕；
6. 单站发布 `422 insufficient_stations`，现场不变；
7. 三站发布加权平均：独立复算与落盘权重逐元素一致（rtol 1e-12），封轮/开新轮/来源记录正确；
8. **更正与发布交错**：A) 更正先于快照生效 → 合并采用 r2 并按新样本数加权；B) 快照后获锁的更正/新站 → 错轮退回，封轮前数据完好、新轮为空；
9. 发布失败注入：写盘前抛错，轮次仍开放、上报完整、无半成品文件；复位后重试成功；
10. HTTP 层失败注入返回 500 且开关自动复位；
11. **重启持久化**：失败后关进程再开，同一份 SQLite/权重恢复现场，补报后发布成功，再次重启可在新轮继续上报；
12. 封轮后旧轮上报错轮退回；历史轮次权重与来源可查；
13. 站端岭回归训练权重走完整 HTTP 流程，发布数值独立复算一致。

站端轮次正确性 11 项（`tests/test_station_client.py`，真实 uvicorn，新增）：

- c01 新上报按下载响应头轮次提交，文件按 `round_<n>/` 分轮留存且元数据含
  轮次/样本数/SHA-256；
- c02 `--round N` 下载第 N 轮起始权重；旧轮已封时 `wrong_round` 退回且**不
  错投当前轮**，本地文件仍按下载到的轮次留存；
- c03 封轮后 `--resend` 旧文件走历史核实，不写入新轮；
- c04 开放轮 `--resend` 返回 `duplicate`，库中只计一次；
- c05 本地有、平台无的旧文件：历史核实无匹配 → 停发（退出码 1）；
- c06 多笔候选未指定轮次 → 非交互取消（退出码 2）；模拟 TTY 操作员选轮后
  正常重传；
- c07 旧版无 `round_no` 元数据的文件 → 提示归属不明并停发；
- c08 历史查询接口故障（模拟 503）→ 提示“暂无法确认”并停发；
- c09 **封轮交错**：在 POST 到达前封轮，客户端按下载轮次提交被 `wrong_round`
  退回，新轮零污染；随后 `--resend` 核实无记录、停发；
- c10 `--resend --round 9` 本地无该轮文件 → 明确报错退出；
- c11 同站同修订同轮本地异文拦截（要求递增修订号）；同文重跑复用文件并
  `duplicate`。

### 真实进程端到端手测（uvicorn + `station_client.py`，2026-12-02）

- 三站第 1 轮 r1 上报全部 201，本地生成 `round_1/PS-0x_r1.{npz,json}`，
  元数据轮次/样本数/哈希与平台记录一致；
- 开放轮 `--resend` → 200 `duplicate`，平台记录数不增加；
- 封第 1 轮进入第 2 轮后重传第 1 轮旧文件 → 客户端查第 1 轮历史，按
  站号/修订/哈希/样本数匹配到 `accepted` 记录，提示“此前已接纳，无需重传”，
  第 2 轮上报数保持 0；
- **封轮交错实测**：经一次性代理在“下载起始权重之后、POST 到达之前”封第 2
  轮 → 客户端仍按下载到的第 2 轮提交，收到 `409 wrong_round`，文件留存于
  `round_2/`，第 3 轮零上报；对该被退回文件 `--resend` → 历史无匹配、停发；
  对同轮已接纳文件 `--resend` → 匹配成功、无需重传；
- **换轮重传实测**：同站同修订在 `round_1/`、`round_2/` 各有一份时，
  `--resend` 不列 `--round` 打印候选清单；真实 PTY 下输入序号可选中第 2 轮
  并完成幂等重传，管道（非 TTY）下自动取消；
- 历史查询接口返回 503 时重传 → “暂无法确认……本次停发”，平台各轮上报数
  不变；平台完全不可达时在下载起始权重阶段即停发；
- 仓库自带的旧版平铺文件（`examples/local_weights/*.json` 无 `round_no`）
  → 警告归属不明并停发，未发出任何请求；
- 联训网页 `GET /` 可打开，含“封轮发布”按钮；历史轮次表新增“按轮次查上报”
  展开项，调用 `GET /api/rounds/{n}/reports` 展示每轮上报与最新已接纳视图
  （页面脚本经 `node --check` 语法校验）。

## 六、未完成项 / 已知边界

1. **本环境未实际执行 `docker compose build/up`**（无 Docker 守护进程）；
   Dockerfile、compose、healthcheck 与卷配置已写好，本次仅以本机 uvicorn
   真实进程等价验证，需在有 Docker 的机器上验证一次。
2. 当前为单进程部署（一把进程内锁串行化写事务 + SQLite WAL）；多副本水平扩展
   需改用数据库行锁/事务级互斥或引入分布式锁。
3. 权重为演示用小型线性模型（`.npz`）；接入真实振动网络时需同步扩展
   `STRUCTURE_KEY` 与 `parse_weights`，并建议增加上报大小限制和站号白名单/鉴权。
4. 接口暂未加认证鉴权与 HTTPS，联训网页为无依赖单页；生产部署需放反向代理后加鉴权。
5. 失败注入开关（环境变量/标志文件）是演示与演练设施，生产配置应保持关闭。
