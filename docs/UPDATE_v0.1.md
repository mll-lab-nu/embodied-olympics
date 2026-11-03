# Embodied Olympics 框架 v0.1：给各运动负责人的更新

[English](UPDATE_v0.1.en.md)

**提交前必读**：通用标准和全平台资源设定（含 11-01 / 11-02 新规则）在 [STANDARDS_zh.md](STANDARDS_zh.md)，提交前逐条对照；本文只讲 v0.1 迁移怎么做。

## 这一版的重点

- 现在最想要的是**人形工程师赛道的 GPU 模式、什么都不给**：`[seat.low] policies = []`，每个座位半张 RTX PRO 6000，agent 在准备时间里自己训练控制器。**运动员赛道这一版不强制支持**：release PR 可以先不做，在发布卡的“阻塞”里写明。下面只涉及运动员赛道的要求都标了“支持运动员赛道时：”。
- 不需要 GPU 的运动（非人形的工程师座位、运动员座位）不给 GPU；“GPU 模式、什么都不给”只针对人形工程师赛道。非人形工程师赛道同样按什么都不给，只是没有 GPU。
- 某项运动确实做不到这条原则时，可以从策略目录里列一个预置策略作后备（例如 G1 的 FALCON），写进 `policies`，理由写进发布卡。目标仍是统一的一条原则：什么都不给。我们认为它做得到。

读者：负责运动的同学和你们的 coding agent。本文对应 main `e81daa06c`（core 0.5.10；集成 #506 合入了 #482、#493、#503、#502，#517 合入了座位 16 vCPU、`min_seat_vcpu`、MIG 半卡分配 #505 和测试时限 #513）。

**截止**：CT 周一 10:00（北京时间周二 00:00）每项运动交一个 release PR（自审通过，PR 里点名一位队友做审核人）。周一白天交叉审核；周一晚上组会，大家一起讨论审核好的运动。这期间 Chi 会和每人单独 meet 一两次，讨论负责的运动和遇到的问题。

第 1 节是硬性要求，每条写了在代码里做什么、怎么检查；第 2、3 节讲 L1–L3 和各运动的 ×1 做法；第 6 节是按顺序做的清单。

## 1. 硬性要求（MUST）

### 1.1 硬件和 CPU 预算

一场比赛 = 一台 48 vCPU 的机器（g4-standard-48，3 个 L3 域，每域 16 vCPU）。vCPU 是硬件线程，1 个物理核 = 2 个 vCPU。每个选手座位（运动员和工程师）16 vCPU，正好一个完整的 L3 域；世界 12 + 系统 2 共用第三个域；16 + 16 + 12 + 2 = 46 ≤ 48。座位从不跨 L3 域。这些都已在 main 上：座位 16 vCPU、MIG 半卡分配、按 L3 域钉座位和平台座位（#505）。

| 部分 | vCPU | GPU |
|---|---|---|
| 工程师赛道座位 | 16（一个 L3 域） | 人形格式：半张 RTX PRO 6000（MIG `2g.48gb+gfx`，48 GB，约 1.1 张 RTX 4090）；非人形：无 |
| 支持运动员赛道时：运动员赛道座位 | 16（一个 L3 域） | 无 |
| 平台座位（脚本对手） | 16，和选手座位相同 | 无 |
| 世界容器 | 12，内部固定：物理+裁判 2 / 画图 8 / 规划 worker 2（工程师赛道没有规划 worker，这 2 个给画图） | 无（相机图用 CPU 画） |
| 系统 | 2 | — |

不需要 GPU 的运动（非人形的工程师座位、运动员座位）不给 GPU；“GPU 模式、什么都不给”只针对人形工程师赛道。非人形工程师赛道同样按什么都不给，只是没有 GPU。

数字只在一个地方：座位在 `framework/task/defaults.toml` 的 `[seat.cpus]` / `[seat.gpu]`（外部用户参考的最少座位在 `[seat.min_cpus]`），世界和整机在 `core/machine.py`。

**在代码里做什么**
- `sport.toml` 里删掉所有 `sim_cpus`、`plan_cpus` 和 `[pool] cpus`。生成器会拒绝它们。
- `[platform_seat] cpus` 按实测声明（11-01 定）：量过脚本对手程序每步用时和回复迟到，写最少够用的 vCPU 数（1 到选手座位大小），同时写 `measured` 说明出处；没测过就不写，默认是赛道座位大小（16）。例：HSL `cpus = 4`。
- 在 `[machine]` 里声明三个最少值：`min_seat_vcpu`（座位最少几个 vCPU；默认取 `[seat.min_cpus]`：运动员 4、工程师 8，你的运动不同才写，可按 `"<赛道>"` / `"<格式>.<赛道>"` / `default` 写表）、`min_world_vcpu`（世界容器最少几个 vCPU 能稳定跑）和 `min_render`（那时的画图配置 `{workers, procs, threads}`）。`min_world_vcpu` 可以写一个数，也可以按 `"<格式>"` / `"<格式>.<赛道>"` / `default` 写表；没测过写 `"VCPUMIN"`。这些值只给外部用户参考，正式测评一律用座位 16、世界 12。示例：`sports/soccer_hsl/sport.toml`。

**怎么检查**
- `python3 tools/generate.py machine <sport>` 打印每个任务的整机表；每个任务都要 `fits`（超过 2 个选手座位的格式除外，见第 5 节）。
- `python3 tools/generate.py check` 通过（没有被拒绝的字段）。

### 1.2 实时 ×1 和相机

- 每场比赛都按真实时间 ×1 跑，不慢放：正式格式 `slowdown = 1`。
- 相机每个控制步出一帧（`camera_model = "stream"`），延迟 L = 2 个控制步（`latency_steps = 2`）：足球控制步 20 ms → 40 ms；羽毛球 10 ms → 20 ms。
- 画图方式按正式配置固定一种，现在是 CPU。
- 例外（支持运动员赛道时）：羽毛球 G1 运动员赛道暂按 ×20（规划器长尾，修好后改 ×1），以决定记录为准（决定记录「运动员赛道规划 worker（通用规则）+ 击球规划 5 条」：Franka 运动员任务改 ×1，G1 等回合中接球修好再改）。

**怎么检查**：在世界 12 vCPU 下跑一场参考程序的比赛，`final.json` 满足：迟到帧 ≤ 0.05 %，世界落后时间表的 p99 < 10 ms，迟到生效的命令（`integrity.late_acts`）为 0，重放和比赛逐位相同。

**×1 怎么做到的**：画图分给并行的 CPU worker（K 帧同时画 / 每帧 P 个进程 / 每个进程 LP 个线程，即 `RO_CAMERA_WORKERS` / `RO_CAMERA_PROCS` / `LP_NUM_THREADS`）；选手画面用简化网格（例如机器人约 20 % 面数、Panda 30 %）并关掉抗锯齿；脚本对手和规划器移出世界线程，各占自己的 CPU；座位里的 `game` 命令一次从约 100 ms 降到约 13 ms；世界容器统一 12 vCPU。实测各格式的最少稳定世界在 4–10 vCPU 之间，12 都能过。你的运动太慢时，先照第 3 节的做法改，再报阻塞。

### 1.3 真实性

- 所有人形机器人（G1、H1、T1、T2）的 PD 阻尼改成隐式积分（`body.toml [controller] pd_damping = "implicit"`，已在 main）。在旧物理上调的增益、控制器和参考程序都要重新检查，必要时重调。
- 真实限制 A+B+C 照旧适用（厂商模型、转子惯量、力矩—速度曲线）。

**怎么检查**：你的参考程序在新物理上重跑，表现合理（不摔、能完成核心动作）；`tools/check <sport>` 通过；golden 有变化就重录并在 PR 里说明。

### 1.4 脚本对手按选手座位跑

平台的脚本对手（L1–L3 等）一律当一个选手座位：独立进程，和选手同样的 CPU 预算，观测同样晚 L 步，命令走同一条 act 路径、到达后的下一个控制步生效（core 0.5.6，`core/platform_seat.py`）。

**在代码里做什么**：实现 `Match.platform_seats()`、`Match.platform_observe(side, k)`、`Sport.platform_program(side, cfg).decide(job)`，在 `sport.toml [platform_seat]` 里声明。然后在这套机制下重标 L1–L3。参考：`core/tests/test_platform_seat.py` 和它的 `fixture_seat`；运动侧的例子见 SSL #496（待合并）。

**怎么检查**：`final.json` 的 `integrity.platform_seat` 有记录（观测、回复、丢弃的回复、接收步数）；L1–L3 重标结果写进发布卡。

### 1.5 运动员赛道的规划 worker

支持运动员赛道时：运动员赛道的平台技能规划（例如击球规划）放在每个座位独占的规划 worker 里：每座位独占固定 vCPU、各座位相同，规定步数内交回，结果记录下来，重放直接用。

**在代码里做什么**（支持运动员赛道时）：`sport.toml` 写 `plan_workers`（0 = 没有规划器；工程师赛道没有）。不写 `plan_cpus`。

**怎么检查**（支持运动员赛道时）：`final.json` 的 `integrity.plan_workers`；迟交（plan_miss）为 0 或写进阻塞。

### 1.6 工程师赛道给哪些策略

- `[seat.low] policies = []` 是默认：什么都不给（这一版的目标，见开头）。确实做不到时，才从 `bodies/policies.toml` 里明确列出 id 作后备，理由写进发布卡。生成器只把列出的策略文件放进座位，并只在提示词里写给了的策略。
- G1 的走路策略不在 `body.py` 里了（各自成模块）。世界里用到 G1 走路 / 踢球技能的运动，要在 `[isolation] skill_code` 里列出这些文件。

**怎么检查**：`python3 -m bodies.policies check`；`python3 tools/generate.py check` 不报 `policies` / `skills` 类错误。

### 1.7 练习

- 练习对手三种：`none`（对方不上场）/ `practice_player`（练习选手：黑盒，单独容器，只能经练习服务交互，权重隔离）/ `self`（自己的程序）。
- 一律说“练习选手 / practice player”，代码、文档、提示词里都不出现 “NPC”。
- 工程师座位只放 `seat/toolkit.toml` 声明过的文件（带 sha256），不放平台技能的权重和代码。

**怎么检查**：`grep -rni npc sports/<sport>` 无结果；`python3 -m skilleval.toolkit check sports/<sport>/seat/toolkit.toml`；生成器的 `weights` / `skills` 检查通过。

### 1.8 提示词

座位说明由 TaskSpec 生成（8 章：目标 / 规则与计分 / 比赛流程 / 机器人与接口 / 资源与练习 / 程序运行 / 限制 / 参考），数字全部来自配置。不写手工的提示词文字；工程师赛道的说明只讲座位里有什么、怎么控制。

**怎么检查**：`python3 tools/prompt_matrix.py <sport>` 报告 0 个问题。

### 1.9 版本号

任何会改变比赛的改动（物理、规则、观测、动作、时间、资源）都要升运动的 revision（`sport.toml [sport] revision` = `plugin.REVISION`）。

**怎么检查**：PR 描述里写出新旧 revision 和改了什么。

### 1.10 CI

CI 现在跑各运动自己的测试文件（`tools/ci/runner/sport_tests.sh`）。先接入 soccer_hsl，其他运动的测试在 main 上全绿后加入。

**在代码里做什么**：让 `sports/<sport>/tests/` 全部通过，然后把文件加进 `sport_tests.sh` 的 `FILES`。已知失败写进 `SKIP` 并注明原因。

测试有时限（core 0.5.8，#513）：每个测试超过时限就判失败，失败行里附所有线程的 traceback，然后接着跑下一个。时限用 `sport.toml [check] test_timeout_s` 或 `RO_TEST_TIMEOUT_S` 设，否则用整轮剩下的预算。实时运动的 no_draw / mirror 每个组合只跑 1 个种子（`[check] test_seeds` 可改）。

**怎么检查**：`tools/ci/runner/sport_tests.sh --only <sport>` 全部通过；`tools/check <sport>` 没有超时的测试。

### 1.11 发布框架 v0.1

- 四步：设计 / 实现 / 验证 / 发布。
- 四条原则：P1 真实世界依据、P2 具身有效性、P3 能力相关性、P4 非退化竞技。
- 证据门槛：E2 能力敏感性（每项主要能力有受控对照），加上人看真实 agent 比赛视频。
- 每项运动一页**运动发布卡**，五个部分：做什么 / 哪些能力重要 / 证据 / 阻塞 / 人的决定。

框架页：http://host-1.example.org:8042/agent-sports-site/release/framework/
发布总览：http://host-1.example.org:8042/agent-sports-site/release/ 。上面的发布卡都是审核中的草稿；HSL 的示例卡等 Chi 审完再补。现在就按五个部分写自己的卡，不用等示例。

## 2. L1–L3：脚本对手的等级

每项运动都要有一组固定的脚本对手：L1 最弱，L3 最强。等级之间只在决策上削弱（反应延迟、决策间隔、瞄准容差、出手距离等），物理和机体限制一律不改。它们是开发时最便宜的检验工具，任何模型比赛之前就能用。

**用途 1：标定。** 平台的参考程序对每一级要有已知的胜率。例：HSL 换自然步态后只调决策重标，真值参考对 L1 / L2 / L3 各 40 场，胜 98 / 80 / 53 %（目标 95 / 85 / 55 %）；等级之间 L2 胜 L1 14/20，L3 胜 L2 18/20，L3 胜 L1 8/10。改成隐式 PD 后复测 95 / 82 / 52 %，在 ±10 个百分点内，不用重标。

**用途 2：找 bug。** 梯子坏了，就说明时间、物理、感知或规则有问题：L3 输给 L1、参考程序在 ×1 下输掉、超时、迟到的命令、靠漏洞赢。实际的例子：

| 运动 | 梯子暴露的问题 |
|---|---|
| HSL | ×1 下相机参考程序对 L2 全输：原因在参考程序本身（单线程看一帧 120–130 ms），时间和画面都正常 |
| 无人机 | ×1 下参考程序跑得比 ×10 差（4/6、5/6、3/6、1/6 轮），改成双线程参考后 L1、L2 两条赛道都 12/12；L3 还是 4/12、6/12 |
| 羽毛球 G1 | ×1 下平台的参考 G1 接不回球（每分都是发球得分）：技能层规划太慢 |
| SSL | 脚本队改成平台座位时发现 core 的问题：每个世界步一条回复占着锁，积压越来越多（已修） |

**用途 3：这次更新后要重标。** 脚本对手现在按选手座位跑（第 1.4 节：同样的 CPU、同样晚 L 步、同一条 act 路径），强度可能变化。例：SSL 改成平台座位后 L1 10/10、L2 8–9/10、L3 2/10，强度没变，不用重标。

**每项运动要做的：**
- 有 L1–L3（只在决策上削弱）。
- 参考程序对每一级的胜率写进发布卡的“证据”。
- 任何改变比赛的改动之后重跑一次。

## 3. ×1 是怎么做到的（按运动）

| 运动 | 做法（代码位置） | 状态 | 实测 |
|---|---|---|---|
| 足球 HSL | 每步相机 `core/stream.py FrameStream`；并行画图 K/P/LP（`core/observe.py TilePool`，`core/workers.py`）；只给相机的简化网格、关抗锯齿（`sport.toml [observation.camera_lod]`，`core/observe.camera_opts`）；客户端按座位的请求额度限速（`core/client.py _Pace`，原来固定每两次调用隔 60 ms）；`game` 提速（#471） | 已合并（#463，core 0.5.0–0.5.4） | L = 2 下教练格式迟到帧 0–0.05 %；一场 duel 放得进 16 + 2 × 6 核，世界落后 p99 2.5–3.1 ms，重放逐位相同 |
| 羽毛球 Franka / G1 | 自己画图的运动也每步出帧（core 0.5.5，`Match.camera_job`）；简化网格 + 每帧多进程画（`render_procs`）；脚本对手的规划移出世界线程（`sim/opp_planner.py`，D2）；世界进程的其他线程钉到自己的 CPU（`core/workers.pin_host_threads`）；每个正式配置固定一种画图方式（`[observation] render_backend`，D4）；轨迹检查向量化（`plugin._take_effect`）；运动员击球规划提速（`sim/bm.py PLANNER = "x1"`；G1 `fastplan.py`） | #482 今天合并；#483 / #484 / #485 / #491 / #492 待合并；G1 运动员赛道暂留 ×20，回合中接球修好再改 | 一帧 88/90 → 21/23 ms（简化网格）→ 12/13 ms（2 个进程）；×1 duel 世界落后 p99 5.1–5.5 ms，迟到帧 ≤ 0.05 %，迟到命令 0；Franka 运动员规划 p99 3227 → 86 ms |
| 无人机 | FPV 画面用 CPU 画、简化场景（`race.py CAMERA_LITE` / `camera_lite`：关阴影、细分 numquads 2、粗平面网格）；L = 2；工程师参考程序双线程（控制线程每步发命令，相机线程每 0.1 s 决策；`builtin_players.py OpenReference.play`） | #488、#499 待合并 | 一帧 p50 96–135 → 7–9 ms；4 机同场帧 p99 11 ms，L = 2 下无迟到；60 场迟到命令 0 |
| SSL 足球 | 22 个机器人的伺服一次向量化（`bodies/servo.py PlanarBase.step_many`，逐位相同）；只给需要的机器人跑 1 kHz 杂项（`Group.substep`）；轨迹规划提速（`Plan2D`）；SSL-Vision 放进单独进程（`sim/vision.py VisionProc`）；每步只建一次观测，放在世界锁外；脚本队改成平台座位（#496） | #490、#496 待合并 | 世界一步 p99：duel 12.2 → 5.3–5.9 ms，match 22.2 → 9.7 ms；平台座位后 match 9.7 → 5.8 ms；10 万多条命令迟到 0，重放逐位相同 |

**用到你的运动上**：先看你的瓶颈在哪一类，再挑对应的一行照做：画面慢学 HSL / 无人机，世界一步慢学 SSL，规划器慢学羽毛球。

**通用做法：先测，再按顺序改。**
1. 测三样：世界一步 p99（要明显小于一个控制步）；画一帧的 p99 对比 L × 控制步；`final.json` 里的迟到帧（≤ 0.05 %）、迟到命令（0）、世界落后 p99（< 10 ms）。
2. 画面慢：简化网格、关抗锯齿和阴影、粗平面网格、PNG 压缩级别 1；然后调 K / P / LP。
3. 世界一步慢：先 profile；逐位相同地向量化或改标量运算；golden 不变。
4. 把重活移出世界线程：感知 / 视觉进程、脚本对手（平台座位）、规划 worker；观测在锁外每步只建一次；其他线程钉到自己的 CPU。
5. 参考程序：控制线程和相机线程分开，控制线程用 act 回复里的 `now` 取状态，按延迟往前预测。
6. 都做了还不够，写进发布卡的“阻塞”。

## 4. 已更新

| PR | 改了什么 |
|---|---|
| #482 | core 0.5.5：自己画图的运动也每步出相机帧；只给相机用的简化网格；每帧分多个进程画 |
| #493 | core 0.5.6：脚本对手按选手座位跑；运动员赛道每座位独占的规划 worker |
| #503 | core 0.5.7：`core/machine.py` 统一上限（世界 12）；`defaults.toml [seat.gpu]` 半张 RTX PRO 6000、`[seat.cpus]`（PR 里是运动员 4 / 工程师 8，座位大小现定为 16，见第 1.1 节）；`[machine] min_world_vcpu` / `min_render`；`sim_cpus` 删除 |
| #502 | CI 跑各运动的测试文件；soccer_hsl 真实限制测试改读 `qfrc_actuator` |
| #517 | 座位 16 vCPU（两条赛道，一个 L3 域）+ `min_seat_vcpu`（`defaults.toml [seat.min_cpus]`）；羽毛球 G1 一串和无人机 ×1 |
| #505 | MIG 半卡分配；座位和平台座位按 L3 域钉 CPU |
| #513 | core 0.5.8：testkit 每个测试有时限，超时失败并附 traceback；tools/check 不再留下容器 |
| #489 | 所有人形机器人隐式 PD 阻尼 |
| #486 | 工程师赛道 `[seat.low] policies` 列表 + 策略目录 `bodies/policies.toml` |
| #467 | G1 的走路策略移出 `body.py`，各自成模块、按名字导入 |
| #480、#497 | CI 只跑改动影响的部分；单元测试拆成三个并行 job |
| #461、#473 | 统一座位说明：8 章、从 TaskSpec 生成、提示词 lint |
| #471 | 座位里的 `game` 命令约 100 ms → 约 13 ms |
| #447、#455–#460、#462 | 练习选手（改名 + 框架机制 + 权重隔离）；练习对手 `none` 时对方不上场 |
| #450–#453 | 循环赛平局（不加点球）；半场复盘 600 s |

## 5. 还没更新 / 待定

- 超过 2 个选手座位的格式（无人机 race、赛车 race、沙排 / 足球 / HSL 的团队格式）在 16 vCPU 座位下放不进一台 48 vCPU 机器。这一版不设定它们的机器，是否收录也还没定，选定 CPU 硬件后再定；TaskSpec 里标为 `fits = false`。
- 每个机器人一个工程师座位的人形团队格式（soccer_hsl team-lowlevel、basketball3x3 team）还没调试过，这一版不设定机器和 GPU。团队赛现在用教练格式（一队一个座位）。
- HSL 的示例发布卡不在 v0.1 里，Chi 审完后再补；各运动现在按五个部分的模板写。
- 发布流程文档（RELEASING / CHANGELOG / CONTRIBUTING，#501）还没合并。

## 6. 你要做什么（release PR 清单，按顺序）

1. 把 main 合进你的运动分支（普通 merge，不 rebase）。
2. 重新生成：`python3 tools/generate.py`，再 `python3 tools/generate.py check`。
3. 在 `sport.toml [machine]` 填 `min_world_vcpu` 和 `min_render`（世界没测过写 `"VCPUMIN"`）；`min_seat_vcpu` 默认是运动员 4、工程师 8，你的运动不同才写。
4. 删掉 `sim_cpus`、`plan_cpus`、`[pool] cpus`。
5. 先做工程师赛道、什么都不给：`[seat.low] policies = []`。人形格式走 GPU 模式，座位配半卡（`[pool] gpus = 1`）；非人形格式同样什么都不给，不配 GPU。参考程序、验证和发布卡都先按这条赛道做。
6. 确实做不到时，才在 `policies` 里列目录中的预置策略（例如 G1 的 FALCON）作后备，理由写进发布卡；用 G1 技能的运动检查 `[isolation] skill_code`。
7. 运动员赛道可选：这次不支持就在发布卡“阻塞”里写明。
8. 在 ×1、L = 2、隐式 PD 下重跑参考程序；有脚本对手的运动改成平台座位并重标 L1–L3，参考程序对每一级的胜率写进发布卡“证据”（第 2 节）；改变比赛的就升 revision。
9. `python3 tools/prompt_matrix.py <sport>`：0 个问题。
10. 跑你的运动测试：`tools/ci/runner/sport_tests.sh --only <sport>`（先把文件加进 `FILES`）。
11. 写运动发布卡，放在 `docs/release/<sport>_zh.md`（英文 `docs/release/<sport>_zh.en.md` 可选）。按五个部分写（做什么 / 哪些能力重要 / 证据 / 阻塞 / 人的决定），不用等示例卡；发布总览里的卡是审核中的草稿，可以参考：http://host-1.example.org:8042/agent-sports-site/release/ 。不要放进 `sports/<sport>/`：那里的每个文件都会拷进仿真目录、算进任务的 world_plugin 摘要，改一次卡就会改变任务标识。
12. PR 描述：按设计 / 实现 / 验证 / 发布四步各写一份自审清单（对照第 1 节逐条打勾），并点名一位队友做审核人。
13. 做不到的要求写进发布卡的“阻塞”（原因、负责人、下一步），**照样按时提交**。

## 7. 有困难找谁

找 Chi。某条硬性要求在你的运动上做不到，尽早说。
