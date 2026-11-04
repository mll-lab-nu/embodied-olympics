# Embodied Olympics

**Given fixed resources, can general AI agents autonomously develop, run and improve embodied systems to win
sustained physical competitions?** Embodied Olympics answers this with physically simulated sports (MuJoCo): an AI
agent (Claude Code, Codex, ...) gets a robot, a venue, an opponent and a compute budget, writes the programs that
play, runs them in the match, watches the result and improves them.

Code ids keep the earlier names: the repository is `roboolympics`, the launcher is `./eo`, the simulator images are
`eai-olympiad*`. Where the code came from: [NOTICE](NOTICE).

**Sport owners**: framework v0.1 update and release PR checklist: [docs/UPDATE_v0.1.en.md](docs/UPDATE_v0.1.en.md) ([中文](docs/UPDATE_v0.1.md)).

## 提交前必读 / Before you submit

Every sport PR follows the common standards in **[docs/STANDARDS_zh.md](docs/STANDARDS_zh.md)** ([English](docs/STANDARDS.en.md)); go through them before you open a release PR. 每个运动 PR 提交前逐条对照通用标准。

| | 中文 | English |
|---|---|---|
| [R](docs/STANDARDS.en.md#res) | 资源通用设定：座位 16 vCPU、世界 12、系统 2，一台 48 vCPU 机器；工程师座位 32g / pids 8192；GPU 档按证据设、不限于人形（半张 RTX PRO 6000；人形工程师默认给）；平台座位按实测；每个 `docker run` 带 `--pids-limit` 和 `--memory` | Shared resources: seat 16 vCPU, world 12, system 2 on one 48-vCPU machine; Engineer seat 32g / pids 8192; a GPU tier by evidence, not only humanoids (half an RTX PRO 6000; humanoid Engineer by default); platform seats sized by measurement; every `docker run` with `--pids-limit` and `--memory` |
| [A](docs/STANDARDS.en.md#a) | 比赛与评测：规则贴近规则书；参考程序和对手够强（L1 < L2 < L3，冠军为最高级）；能力有对强对手的对照证据；复盘窗口固定；隐藏种子 | Competition & evaluation: rules close to the rulebook; strong reference and opponents (L1 < L2 < L3, champion on top); capability evidence against strong opponents; fixed review windows; hidden seeds |
| [B](docs/STANDARDS.en.md#b) | 仿真真实性：A+B+C；×1、相机 L = 2；座位里的时间说法属实（`game time`） | Realism: A+B+C; x1, camera L = 2; time statements in the seat are true (`game time`) |
| [C](docs/STANDARDS.en.md#c) | 接口与资源：赛道条件统一；提示词全从配置生成；练习选手是我们最强的程序，练得到比赛难点 | Interface & resources: one rule for tracks; prompts generated from config; the practice player is our strongest program and drills the hard parts |
| [D](docs/STANDARDS.en.md#d) | 公平与完整性：座位拿不到真值和种子；每个端点做泄露测试 | Fairness: no truth or seeds in the seat; leak-test every endpoint |
| [E](docs/STANDARDS.en.md#e) | 验证与运行：先自己挖漏洞再跑模型；golden、CI、重放内存；每座位记录 GPU / 准备 / token | Verification: hunt exploits before model runs; goldens, CI, replay memory; per-seat GPU / preparation / tokens |
| [P](docs/STANDARDS.en.md#p) | 提交流程：一个功能一个草稿 PR（`[skip ci]`），一批一次 CI；代码不写站点名；原始数据保留 | Process: one draft PR per feature (`[skip ci]`), one CI per batch; no site names in code; keep raw data |

## Two tracks

| Track | The agent gets | It builds |
|---|---|---|
| **Athlete** | the sport's skill API (e.g. `hit`, `kick`, `throw`), executed by the platform's controllers | the competitive decisions: where, when, which skill, against this opponent |
| **Engineer** | the robot model, joint / actuator interfaces with real limits, proprioception, generic engineering tools (IK / FK, optimisers, planners); no sport skills | the robot's control itself, from joint commands up |

In both tracks the agent sees what a real competitor would: **its cameras, its own body state and the referee's
information** (score, calls, phase). Simulator ground truth (ball state, the opponent's state) is never exposed. Only
the match result counts.

## The framework in brief

| Concept | What it is | Where |
|---|---|---|
| **Task** | one sport, format and track, frozen: TaskSpec, instruction, source manifest, lock, release digest | `framework/task/`, `tasks/<task>/` |
| **Entry** | a player: model + harness + configuration (`opus`, `astra`, ...) or a built-in (`oracle`, `nop`) | `players/players.toml` |
| **Competition** | fills a Task's seats with Entries, plans Fixtures (seeds, seatings), ranks the Verdicts | `framework/competition/`, `competitions/` |
| **Run** | one Fixture played once: the Runner starts the world and the seats, seals the evidence, asks the Judge | `framework/run/` |
| **Backend** | where a Run's containers live: Compose (default) or Harbor (the pinned multi-seat fork) | `framework/backends/` |
| **World + Host** | the sport's World plugin (physics, rules, observation, referee; contract `eo-world/1` in `core/sport.py`) inside the shared Host (real-time / turn service, clock, bit-exact replay) | `sports/<sport>/`, `core/` |
| **Judge** | the verdict as a pure function of the sealed evidence; judging again must reproduce it | `framework/judge/` |

```bash
./eo run --task tabletennis-match-athlete --entry oracle                    # one match -> runs/<fixture>/run-1/
./eo run --task tabletennis-duel-engineer --entry A=oracle --entry B=oracle  # a duel
./eo comp plan competitions/<id>.yaml && ./eo comp run <id>                 # a competition
./eo judge runs/<fixture>/run-1                                             # judge again from the evidence
```

Setup, every command and how to add a sport: **[docs/QUICKSTART.md](docs/QUICKSTART.md)**. Contribution rules:
[CONTRIBUTING.md](CONTRIBUTING.md). Design notes: [docs/framework_zh.md](docs/framework_zh.md).

## What each directory is

| Directory | What it holds |
|---|---|
| `framework/` | the framework packages: `task/`, `run/`, `backends/`, `judge/`, `competition/` (the `eo-*` schemas in `competition/fwspec/`), `skilleval/` (the skill-evaluation library of the two tracks), `cli.py` (`./eo`) |
| `core/` | the Host: player protocol, real-time and turn services, episode log and bit-exact replay, the World plugin contract; names no sport and no harness |
| `sports/` | one directory per sport (`sport.toml`, `plugin.py`, simulator, built-in players, tests, golden replays); `sports/hello/` is the template; `sports/_kit/` is physics several sports share (imported as `kit`), `sports/_kit_offline/` its offline tooling (never in a simulator) |
| `bodies/` | the robot library: models, real actuator limits, controllers |
| `players/` | Entries (`players.toml`, `adapters.toml`), the Harbor harness adapters (`harnesses/`), the metering proxy (`metering/`) |
| `renderers/` | camera renderers: MuJoCo (default), MuJoCo showcase, Cycles, Isaac |
| `tasks/` | each task's Task files, generated by `tools/generate.py` (the Harbor package next to them is a build product) |
| `competitions/` | competition definitions (`<id>.yaml`), their state, the pre-season checklist |
| `tools/` | the generator (`generate.py`), sport checks (`check`), goldens (`golden.py`), conformance; `ci/` (static checks, CI runner), `images/` (simulator image recipes and pins), `olympiad/` (older run scripts, broadcast, showcase), `pilots/`, `repath.py` (rewrites pre-tidy paths) |
| `docs/` | quickstart, protocols, construction and screening process, screening reports |

All static checks: `bash tools/ci/run_all.sh`. One sport's checks: `tools/check <sport>`.

## Acknowledgements

The RoboCup SSL sport's practice player is **Sumatra**, the central AI of [TIGERs Mannheim](https://tigers-mannheim.de)
(RoboCup Small Size League, DHBW Mannheim), run unmodified from [their public source](https://github.com/TIGERs-Mannheim/Sumatra)
(commit `496376d7`). We thank TIGERs Mannheim for allowing us to use and redistribute it. Sumatra is not in this
repository; it is built into the image `ghcr.io/mll-lab-nu/eai-olympiad-ssl-sumatra` ([recipe](tools/images/olympiad-ssl-sumatra/)),
which carries TIGERs' licence (educational, research and non-commercial use only), a NOTICE and the list of the
third-party software it bundles. The RoboCup SSL protocol definitions (SSL-Vision, game controller, simulation protocol,
GPL-3.0) are compiled into that image only. See [NOTICE](NOTICE).

## License

Our code: MIT, see [LICENSE](LICENSE). Third-party parts keep their own licences: [NOTICE](NOTICE).
