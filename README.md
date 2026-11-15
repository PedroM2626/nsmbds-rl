# Nintendo DS Reinforcement Learning Pipeline

This repository implements an academic and experimental Reinforcement Learning (RL) research framework designed for simulated Nintendo DS environments (specifically *New Super Mario Bros.*). The pipeline explores both computer-vision-based spatial tracking (bypassing volatile memory pointers via dense optical flow and differential frame subtraction) and direct emulator memory reverse engineering (extracting RAM telemetry, entity graphs, and ROM tile geometries).

The codebase is engineered with MLOps best practices and supports diverse learning paradigms: model-free policy gradients (PPO, RecurrentPPO, ImpalaCNN), self-supervised auxiliary visual representations (Autoencoders, CURL, SPR, DrQ-v2), intrinsic curiosity (ICM), causal sequence modeling (Causal Transformers), evolutionary and model-based World Models (DreamerV3, NE-Dreamer, GA, sep-CMA-ES), and relational Graph Neural Networks (MeanMPNN).

### World 1-1, start to flagpole — the whole run in one clip

![World 1-1 clear dashboard, closing 10 s](media/nsmb_dashboard_preview.gif)

The animation above is the closing 10 s of the run — its last frame is the
stage-clear one. The full clip (27 s, 1280×720) is
`media/nsmb_dashboard_clear.mp4` — GitHub does not stream video out of a
repository tree, so open or download it from
[`media/nsmb_dashboard_clear.mp4`](https://github.com/PedroM2626/nsmbds-rl/blob/main/media/nsmb_dashboard_clear.mp4).

**Every recording in this repository, and what it proves:**

| File | What it shows | Status |
|---|---|---|
| [`media/nsmb_dashboard_clear.mp4`](media/nsmb_dashboard_clear.mp4) | the full 27 s World 1-1 clear with all panels (206 decisions, 4,020 of 4,032 px) | current |
| [`media/nsmb_dashboard_preview.gif`](media/nsmb_dashboard_preview.gif) | the closing 10 s of the same run, inline above | current |
| [`media/nsmb_w11_genetic_clear.mp4`](media/nsmb_w11_genetic_clear.mp4) | the 100% World 1-1 clear evolved via pure Neuroevolution (206 decisions, 4,020 px, 1,032 params) | current |
| [`media/nsmb_w11_genetic_preview.gif`](media/nsmb_w11_genetic_preview.gif) | the closing 10 s of the neuroevolutionary clear | current |
| [`media/nsmb_pipe_top_timesup.png`](media/nsmb_pipe_top_timesup.png) | the frame + velocity trace of the pipe trap: a standstill jump that never advances, timer expired | current |
| [`media/nsmb_w41_dashboard_clear.mp4`](media/nsmb_w41_dashboard_clear.mp4) | the full World 4-1 clear with Dorrie swamp navigation and all panels (106 decisions, 4,344 px) | current |
| [`media/nsmb_w41_dashboard_preview.gif`](media/nsmb_w41_dashboard_preview.gif) | the closing 10 s of the World 4-1 run | current |
| [`media/nsmb_w51_dashboard_clear.mp4`](media/nsmb_w51_dashboard_clear.mp4) | the full World 5-1 clear on ice/snow with all panels (300 decisions, 4,536 px) | current |
| [`media/nsmb_w51_dashboard_preview.gif`](media/nsmb_w51_dashboard_preview.gif) | the closing 10 s of the World 5-1 run | current |
| [`media/nsmb_w61_dashboard_clear.mp4`](media/nsmb_w61_dashboard_clear.mp4) | the full World 6-1 clear with marine trench exit and all panels (133 decisions, 4,119 px) | current |
| [`media/nsmb_w61_dashboard_preview.gif`](media/nsmb_w61_dashboard_preview.gif) | the closing 10 s of the World 6-1 run | current |
| [`media/nsmb_w81_dashboard_clear.mp4`](media/nsmb_w81_dashboard_clear.mp4) | the full World 8-1 clear with all panels (205 decisions, 3,910 of 3,920 px) | current |
| [`media/nsmb_w81_dashboard_preview.gif`](media/nsmb_w81_dashboard_preview.gif) | the closing 10 s of the World 8-1 run | current |
| [`media/pinn_reflex_astar_run.avi`](media/pinn_reflex_astar_run.avi) | reflex + A\* planner run, raw gameplay | historical, **red/blue swapped** |
| [`media/pinn_reflex_pipe.avi`](media/pinn_reflex_pipe.avi) | the pipe trap in motion: timer reaches 0001 with Mario still at the pipe base | historical, **red/blue swapped** |
| [`media/pinn_mpc_run.avi`](media/pinn_mpc_run.avi) | CEM-MPC run over the learned model | historical, **red/blue swapped** |

The three `.avi` files were recorded before the display-buffer fix
(`src/eval_pinn_realtime.py` used to reverse channels the other way), so their
red and blue are exchanged: measured sky in them is R≈247/B≈43 where the
corrected clip reads B≈247/R≈70, and their coins render blue. The runs they
recorded are real and the trajectories are unaffected — the pixels are the only
thing inverted — but read them as history, not as the current look.

It records one episode of the **learned neural policy** (Neuroevolution champion MLP, 1,032 parameters, `models/genetic_policy.npz`) on the live DeSmuME core. Every panel is read
from the same step loop that drives the emulator, so the frame is the evidence:

| on screen | where it comes from |
| --- | --- |
| gameplay, HUD, flagpole | DeSmuME top screen, `display_buffer_as_rgbx()` |
| which stage, px travelled, % of the level | `info["mario_px"]` over the 4032 px flagpole (`eval_pinn_realtime.goal_px()`) |
| the tile grid + pit flags + enemies + floating blocks | the 23-float observation of `src/ram_env.py` + `out/nsmb_geometry.bin` + the parser's bgdat block rects; enemies are anchored to Mario's *live* height and split by the measured hostility set -- hostile types red, coins/items/entities violet, off-window ones tick the panel edge; the ?/brick rows the game renders above the surface draw as one parser-identified class |
| action share (%) over the last 60 decisions | the controller's own action history |
| buttons held this step | `MarioRamEnv._action_keys` |
| reward prediction (green) vs actual (grey) | `models/pinn_nsmb.pt` `step_batch()` reward head |
| SciML panel (reach, units, pits) | `src/tilemap_planner.py` + `out/nsmb_physics.json` |

Measured on this run: **206 steps, 4020 px of 4032 px, the evaluator's goal condition satisfied**. The corresponding genetic-policy evaluation is
[`evals/eval_genetic_w11.json`](evals/eval_genetic_w11.json). The separate
legacy reflex evaluation ([`evals/pinn_realtime_eval.json`](evals/pinn_realtime_eval.json))
takes 245 steps; these are different controllers and runs. The grey spike at the end is the `+100`
terminal bonus the PINN does not predict.

```bash
python tools/export_geometry.py                      # ROM -> out/nsmb_geometry.bin
bash rust/build.sh && python tools/parity_planner.py # Rust == tilemap_planner.py
python tools/record_dashboard.py --controller genetic      # -> mp4 + the inline .gif above
```

**Not only 1-1.** Clearing a level hands the game back to its World 1 map, and
`tools/reach_map.py` turns any unlocked node into a savestate, so the same
pipeline runs on a second course without any hand-made state.
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) §4i and §4j report that route,
the corrected course-file-name mapping, and the first transfer numbers.

## Current results and limits

The [current project status](docs/PROJECT_STATUS.md) links the source evaluations
for specialized-controller clears across seven benchmark courses, the measured
3-1 and 7-1 action routes, and the learned 1-1 genetic policy. Replays use fixed
savestates and do not establish generalization. The multi-world PINN/CEM
experiment recorded 0/27 clears over nine courses; its checkpoint lacks the
additional pipe actions. Details, provenance and commands are in
[PROJECT_STATUS §4aw](docs/PROJECT_STATUS.md#4aw-world-7-1-cleared-pinn-imagination-planning-measured-across-courses-2026-10-27).
The audit of the old PINN split is in §4ax; the corrected episode-stratified training split is in §4ay.
The learned-architecture comparison (every historical architecture re-trained
under the potential reward and the v2 actions, single seed) is
[§18](#18-v2-unified-re-benchmark--every-architecture-under-one-ruler) /
PROJECT_STATUS §4az/§4bd: under stochastic sampling, no gradient-trained
checkpoint clears 1-1 in more than 5 of 30 episodes (3 of 30 among the seed-0
checkpoints).

To replay the measured special-course routes or the imagination benchmark:

```powershell
.venv\Scripts\python.exe tools\eval_special_route.py --world 3-1 --route out\special_courses\route_31_full_clear.json --episodes 5 --out out\repeat_31_full.json
.venv\Scripts\python.exe tools\eval_special_route.py --world 7-1 --route out\special_courses\route_71_full_clear.json --episodes 5 --out out\repeat_71_full.json
.venv\Scripts\python.exe tools\eval_pinn_multiworld.py --episodes 3 --max-steps 450 --out out\repeat_pinn_multiworld.json
```

### World 8-1, start to flagpole — the final gauntlet cleared

![World 8-1 clear dashboard, closing 10 s](media/nsmb_w81_dashboard_preview.gif)

The animation above shows the closing 10 s of the World 8-1 neural-policy recording (205 steps, 3,910 px of 3,920 px; `models/neural_policy_w81.pt`, MLP 64x64). Its recorder uses a horizontal goal threshold. The separately evaluated `world81` controller has its own [evaluation](evals/eval_8_1_clear.json); matching figures do not make it the same policy or run. The full clip with all SciML panels and synchronized spatial grid is [`media/nsmb_w81_dashboard_clear.mp4`](media/nsmb_w81_dashboard_clear.mp4).

## Contents

- [Prerequisites and Installation](#-prerequisites-and-installation)
- [Visual Reward Methodology](#-visual-reward-methodology)
- [Training Architectures & Paradigms](#-training-architectures--paradigms) (§1–§17, incl. [§14 PINN](#14-physics-informed-pinn-world-model--fast-training--real-time-play), [§15 Neuroevolution](#15-compact-neuroevolution-genetic-algorithm--zero-gradient-100-clear-in-206-steps), [§16 IQN](#16-implicit-quantile-networks-iqn--quantile-distributional-rl), [§17 Rainbow DQN](#17-rainbow-dqn--pure-potential-maximum-reward))
- [§18 v2 Unified Re-Benchmark (8 actions, potential reward)](#18-v2-unified-re-benchmark--every-architecture-under-one-ruler) — **the current architecture comparison**; the §6 and §9 tables are historical
- [Experiment Management (MLOps)](#-experiment-management-mlops)
- [Acknowledgments](#-acknowledgments)

---

## 🛠 Prerequisites and Installation

Use a dedicated CPython 3.11 virtual environment and install the pinned dependencies from `requirements.txt`, which includes the CUDA wheel index. On the development machine:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\check_env.py
```

The ROM is not distributed; savestates are not needed (see *Game data* below). The repository was developed on Windows; `check_env.py` reports actual installed versions. A clean installation and the Linux Docker path have not been validated for every optional trainer.

> **Notice:** The `py-desmume` package provides Python bindings for the DeSmuME Nintendo DS emulation core. Without it, the environment falls back to static dummy stubs for non-emulated unit testing.

### Directory Structure

```
mario-ds/
├── data/         # your NSMB (EUR) ROM; savestates built from it (tools/make_states.py); datasets
├── src/          # all environments, models, training + evaluation scripts (flat, import each other)
│   ├── env.py / course.py / ram_env.py / ram_state.py   # DeSmuME env, ROM tile parser, RAM env/state
│   ├── dual_obs_env.py / graph_env.py / multi_area_env.py # pixel+RAM view, entity graph, multi-area courses
│   ├── train*.py / evaluate*.py                          # per-paradigm trainers + benchmark eval
│   └── pinn_world_model.py / tilemap_planner.py          # physics-informed world model + A*/surface planner
├── tools/        # oracles/probes, gates, potential-reward trainers (4ao–4at), v2 re-benchmark (4az)
├── tests/        # no-emulator unit tests (pytest)
├── rust/         # Rust port of the tilemap planner (parity-gated)
├── nedreamer/    # NE-Dreamer (vendored in-tree, not a submodule) — see Acknowledgments
├── models/       # saved policies/checkpoints (.zip SB3, .pt torch, .npz world models); large ones local-only
├── evals/        # benchmark result JSONs (+ evals/rebench/ for the v2 re-benchmark)
├── out/          # oracle outputs, geometry exports, run logs
├── media/        # recorded gameplay clips (.mp4/.gif/.avi) + evidence frames (.png)
├── docs/         # PROJECT_STATUS.md lab notebook, BENCHMARK_PROTOCOL.md, WORLD_MODEL_PINN.md
└── tensorboard_logs/ mlruns/ mlflow.db   # experiment tracking
```

### Game data: only the ROM

The one file you supply is your own dump of *New Super Mario Bros.* (Europe),
SHA-1 `b0f7886720e842ed922569e1bb5c39c0fa090331`, at
`data/0479 - New Super Mario Bros. (Europe) (En,Fr,De,Es,It).nds`. Every
savestate the evaluations start from is **built from that ROM** by a scripted
headless boot (`src/cold_boot.py`, PROJECT_STATUS §4ba). The boot goes through
"Mario Game", File 1 and the opening cutscene to the World 1 map, enters the
course, and writes back a few values read from the original states (the global
frame counter, coins and score). Environments build a missing state
automatically on first use; to build them all up front and check each against
its published run:

```powershell
.venv\Scripts\python.exe tools\make_states.py --verify
```

Existing states are never overwritten. Replayed on the built states, the
published runs of courses 1-1, 2-1, 4-1, 5-1, 6-1 and 8-1 come out identical
episode by episode, and 1-1's frozen parity contract passes. Four
references cannot be rebuilt exactly, because the differing state is not in
RAM; `--verify` reports them as known differences:

| Course | Published run replayed on the built state |
| --- | --- |
| 1-2 | Same 326-step clear and position; total reward +3.0 |
| 7-1 | Same 809-step clear; one enemy is offset by 1 px |
| 3-1 (both starts) | The fixed searched routes die early instead of clearing |

The v2 re-benchmark's pixel arms also see a different first frame (§4ba).

The full pre-commit checks are `.venv\Scripts\python.exe tools\gates.py --all`.
On a fresh checkout, the numbers gate also needs the locally generated
`out/reflex_parity.json` and `out/dashboard_run.json`: run
`tools/parity_reflex.py`, then `tools/export_geometry.py` and the dashboard
recorder with `--controller genetic`. Supply `--out` and `--gif` paths under
`out/` to avoid overwriting the versioned media. The recorder needs the ROM,
the (built) savestate, Rust planner binary (for its default backend) and FFmpeg.

> **NE-Dreamer** lives in-tree at `nedreamer/` (a first-class package, not a git submodule). Run its
> Mario config via `python src/train_nedreamer_mlflow.py` or from `nedreamer/train.py` with
> `--config configs/env/marionds.yaml`. Credit to the upstream project — see [Acknowledgments](#-acknowledgments).

---

## 🔬 Visual Reward Methodology

> **Status (2026-10-13):** the default reward on the visual arm is now the
> **unified RAM reward** (camera-RAM progress, RAM-lives death, RAM clear
> flag) — the same one the RAM arm trains on, so the two arms differ only in
> observations and their numbers are comparable. The visual tracker below is
> retained as the legacy opt-in (`reward_mode="flow"`) and as redundant
> terminal detection; the June-era runs and the n30 benchmark rows were
> measured under it. See PROJECT_STATUS 4s for the full reward ledger.

To avoid rigid coupling with volatile emulator RAM addresses, the baseline visual reward function combines two computer vision heuristics operating on top-screen grayscale observation tensors ($84 \times 84$):

1. **Dense Optical Flow (Farneback Method):** Computes pixel velocity vectors across the background. When the virtual camera tracks the agent to the right, the background shifts leftward, yielding an advance gradient along the X-axis. Directional median filtering isolates background translation from foreground agent motion.
2. **Differential Frame Subtraction (AbsDiff):** Solves the mechanical camera "dead zone" problem, where the agent moves across the screen while the camera remains stationary. Thresholding on frame differences (`cv2.absdiff`) isolates the active entity, extracts its geometric center, and fuses this local displacement into the global camera odometer.

This hybrid visual tracker constructs a synthetic global X coordinate. It prevents *Reward Hacking* failure modes where agents deliberately triggered premature episode termination to exploit camera dead-zone estimation gaps.

---

## 🚀 Training Architectures & Paradigms

All training routines can be invoked via CLI flags.

> **⚠️ Action-mapping correction (2026-10-23) — the visual arm's "dash" was never a dash.**
> The June visual env (src/env.py) labeled KEY_B as "dash". Measured on the 1-1
> savestate (one emulator, state reload per trial): **B is a jump button** — it produces
> the *identical* standing jump as A (peak **67.40625 px**, matching arcs) and adds **no
> speed** (RIGHT+B advances **246.996 px** in 180 frames, exactly the walk), while
> **X/Y are the real dash** (RIGHT+X: **269.957 px**, +9.3% over 180 frames, +23.9% over
> the first 60). So the legacy visual arm had *no dash action and two identical jump
> actions* — its policies could never reach running speed. `MarioNdsEnv` now defaults to
> `actions="v2"` (8 actions mirroring `MarioRamEnv`: X dash, A jump); `actions="legacy"`
> reproduces the old 6-action table byte-for-byte so the committed checkpoints keep
> loading. Consequences, stated honestly: the **n30 benchmark's visual rows are
> legacy/no-dash and were measured under the flow reward** (PROJECT_STATUS 4s) — they
> are **not comparable** with the RAM rows (8 actions, unified reward) or with any `v2`
> run. Details: PROJECT_STATUS §4af, docs/BENCHMARK_PROTOCOL.md.

### 1. Base Reinforcement Learning (PPO)
Standard Actor-Critic optimization where convolutional layers (`NatureCNN`) and policy MLP heads are trained simultaneously from scratch using only extrinsic environmental rewards.

```bash
python src/train.py --timesteps 1000000 --num-envs 4
```
*(The `--num-envs 4` flag launches parallel emulator sub-processes via `SubprocVecEnv`, decorrelating rollouts and maximizing sampling throughput).*

---

### 2. Pretrained Representation Learning (Autoencoder)
To mitigate sample inefficiency when learning directly from high-dimensional visual tensors, the pipeline supports decoupled visual feature pretraining:

* **Unsupervised Pretraining:** A convolutional Autoencoder (CNN Encoder + CNN Decoder) is trained on transition frames gathered via a random exploration policy. The MSE reconstruction loss forces the 512-dimensional latent bottleneck to encode structural geometry, obstacles, and entity boundaries independently of task reward.
* **Feature Transfer:** During downstream PPO training, the pretrained Encoder weights are loaded and frozen (`requires_grad=False`). PPO trains exclusively on top of the latent representation, reducing policy convergence time.

**Execution Pipeline:**
```bash
# Collect random exploration transitions
python src/collect_data.py --num-frames 10000

# Train unsupervised Autoencoder
python src/train_autoencoder.py --dataset "data/mario_dataset.npz" --epochs 20

# Train PPO using frozen visual representations
python src/train.py --timesteps 1000000 --num-envs 4 --use-autoencoder
```

---

### 3. Intrinsic Motivation & Exploration (ICM)
In sparse-reward environments, absence of positive feedback causes policy gradients to vanish. The Intrinsic Curiosity Module (ICM) formulates exploration as internal predictive error minimization:

* **Module Dynamics:** The *Inverse Model* predicts action $A_t$ given feature transitions $\phi(S_t) \rightarrow \phi(S_{t+1})$, ensuring features capture only policy-controllable factors. The *Forward Model* predicts next latent state $\hat{\phi}(S_{t+1})$ from $\phi(S_t)$ and $A_t$.
* **Curiosity Reward:** The Forward Model mean squared error is added to the extrinsic reward. Agents are incentivized to visit states with high predictive novelty.

```bash
python src/train.py --timesteps 1000000 --num-envs 4 --use-icm
```

**Evaluated ICM Runs (100k steps, RecurrentPPO family):**
```bash
python src/train_ppo_recurrent.py --timesteps 100000 --num-envs 4 --use-icm --icm-update-freq 8 --no-tensorboard --run-id ppo_icm_100k
python src/train_ppo_recurrent.py --timesteps 100000 --num-envs 4 --use-icm --use-autoencoder --icm-update-freq 8 --no-tensorboard --run-id ppo_icm_ae_100k
```
*Engineering notes: `--icm-update-freq 8` batches the ICM backward step (intrinsic rewards remain computed at every step, yielding identical learning signal at ~6x faster throughput); `--no-tensorboard` avoids importing TensorFlow overhead; `MLflowCallback` samples `intrinsic_reward` every 50 steps to prevent SQLite lock contention. Measured runtimes: **ppo_icm_100k ≈ 48 min, ppo_icm_ae_100k ≈ 49 min** (4 parallel envs, CUDA).*

---

### 4. Deep Residual Vision (ImpalaCNN)
To improve spatial generalization and representations across challenging platforms, the pipeline integrates the **ImpalaCNN** residual architecture (`src/impala_cnn.py`), featuring stacked ResNet blocks, spectral scaling, and dense convolutional filters.

```bash
python src/train_impala.py --run-id "mario_impala" --timesteps 1000000 --num-envs 6 --n-steps 1376 --lr 0.0003 --ent-coef 0.01
```

**Evaluation:**
```bash
python src/evaluate.py --model "models/mario_impala.zip" --stochastic
```

---

### 5. Model-Based World Models (DreamerV3 via SheepRL)
For sample efficiency via latent imagination rollouts, the project integrates **DreamerV3** through the **SheepRL** framework (Lightning Fabric):

* **Mechanism:** DreamerV3 learns a Recurrent State Space Model (RSSM) consisting of representation, transition, decoder, and reward predictors. The Actor-Critic policy trains entirely in latent imagination rollouts, reducing emulator physical step requirements.
* **Hardware Adaptation:** Configured for CUDA 12.x execution with in-memory ring buffers (`buffer.memmap=false`, capacity 100,000 transitions).

```bash
python src/train_dreamer.py
```

> **Not runnable in the pinned venv (checked 2026-11-01):** `import sheeprl` fails in
> `.venv`, so this trainer was not part of the §18 re-benchmark.

---

### 6. Recurrent PPO, Causal Transformers, and Auxiliary Representation Learning (CURL / SPR)
To handle temporal partial observability without manual frame stacking, the codebase implements **Recurrent PPO** (LSTM policy) and **Causal Transformers**, integrated with online self-supervised representation learning:

#### 6.1. CURL (Contrastive Unsupervised Representations for Reinforcement Learning)
Maximizes agreement between augmented views of the same observation via InfoNCE contrastive loss with bilinear projection $W$:
* Applies spatial `random_crop` transformations across rollout minibatches.
* Target network updated via Exponential Moving Average (EMA).
* Hybrid mode (`--unfreeze-encoder`) fine-tunes pretrained Autoencoder representations online without catastrophic forgetting.

#### 6.2. SPR (Self-Predictive Representations)
Forces the encoder to predict multi-step future latent transitions conditioned on action sequences:
* Evaluates latent prediction consistency via transition model and projection heads without reconstructing pixel tensors.
* Encourages representation geometry to preserve game physics and temporal dynamics.

#### 6.3. Causal Transformer Policy
Replaces recurrent LSTMs with multi-head causal self-attention (`src/transformer_policy.py`), allowing policies to attend over previous trajectory tokens without vanishing gradient degradation.

---

### Historical Architecture Benchmark (100k vs 1M Steps, Det-10 Protocol)

> **Historical (June–September 2026), superseded by [§18](#18-v2-unified-re-benchmark--every-architecture-under-one-ruler).**
> These rows ran on the legacy 6-action table (no dash, two identical jump buttons) under
> the flow-era reward and report reward, not distance; they are kept as an era record.
> Every architecture below was re-trained and re-measured under one ruler in §18.

Initial baseline evaluation across 10 deterministic episodes per model (`num_episodes=10`):

| Configuration (Model) | Mean Reward | Standard Deviation | Maximum Reward |
| :--- | :---: | :---: | :---: |
| **NE-Dreamer (100k steps)** | 378.78 | 179.61 | 847.52 |
| **World Models GA: Encoder + LSTM + Genetic Alg. (100k steps)** | 425.58 | 0.00 | 425.58 |
| **World Models sep-CMA-ES: Hybrid Encoder + LSTM + CMA-ES (104k steps)** | 242.69 | 0.00 | 242.69 |
| **PPO Pure (100k steps)** | 13.10 | 0.00 | 13.10 |
| **PPO SPR (100k steps)** | 254.34 | 0.00 | 254.34 |
| **PPO CURL (100k steps)** | 105.00 | 0.00 | 105.00 |
| **PPO DrQ-v2 (100k steps)** | 74.92 | 0.00 | 74.92 |
| **IMPALA Transformer SPR (1M steps)** | 74.74 | 0.00 | 74.74 |
| **IMPALA CURL Recurrent (1M steps)** | 324.79 | 0.00 | 324.79 |

> **Technical Notes (Historical Det-10 Protocol):**
> 1. **NE-Dreamer (100k):** Exhibited highest peak score (847.52) in 100k steps due to unsupervised world dynamics modeling, though showing variance across seeds (Std 179.61).
> 2. **IMPALA CURL (1M):** Highest stability among model-free architectures (324.79 mean with zero catastrophic drops).
> 3. **SPR vs CURL vs DrQ-v2 (100k):** SPR (254.34) outperformed CURL (105.00) and DrQ-v2 (74.92), as temporal transition prediction accelerated dynamics learning faster than static pixel augmentations.
> 4. **World Models GA (100k):** Reached 425.58 mean with zero standard deviation, reflecting consistent survival up to the 1000-step evaluation cap.
>
> *Later corrections (§18, PROJECT_STATUS 4az):*
> - The NE-Dreamer "100k" budget is unverified: its config counts 4 steps per real env
>   step, and the launch command was not recorded.
> - Note 1's causal explanation was not tested.
> - None of these single-run differences was re-established under the unified protocol.

---

### 7. World Models via Genetic Algorithm (Encoder + LSTM Memory + GA)
Three-tier architecture inspired by Ha & Schmidhuber (2018):
* **V (Vision):** Frozen pretrained CNN Encoder (`models/autoencoder.pth`, 512 latents) as feature extractor.
* **M (Memory):** Supervised LSTM (512+6 $\rightarrow$ 256) trained on 10k random policy frames to predict $z_{t+1}$ from $(z_t, a_t)$.
* **C (Controller):** Compact linear policy $a = \text{argmax}(W[z; h] + b)$ with 4,614 parameters evolved via elitist GA (population 24, Gaussian mutation $\sigma=0.05$).

```bash
python src/train_worldmodels_ga.py --timesteps 100000 --mem-frames 10000 --pop-size 24 --run-id worldmodels_ga_100k
```
*Measured training time (wall-clock, CUDA GPU + single env): 5510.9s (91.8 min) — data collection 498.4s (~8.3 min) + LSTM training 2.9s + GA evolution 5003.9s (~83.4 min). Artifacts: `models/worldmodels_ga_100k.npz` and `models/worldmodels_ga_100k_memory.pth`.*

---

### 8. World Models v2: Hybrid Encoder + sep-CMA-ES + Parallel Workers
Optimized evolution pipeline (`src/train_worldmodels_cma.py`):
* **V:** Pretrained hybrid AE+CURL encoder extracted from `models/ppo_hybrid_ae_curl_100k.zip`.
* **C:** Diagonal sep-CMA-ES (Ros & Hansen, 2008) in pure NumPy.
* **Throughput Optimization:** Parallel pool of 4 persistent environments with staggered initialization, 500-step evolution cap with 1000-step full validation on top-3 candidates, memory collection reduced to 5k frames.

```bash
python src/train_worldmodels_cma.py --timesteps 100000 --mem-frames 5000 --workers 4 --run-id worldmodels_cma_100k
```
*Measured training time: 2648.8s (44.1 min, 2.1x faster than v1) — encoder loading 0.3s + collection 241.2s (~4 min) + LSTM training 3.8s + CMA-ES 8 generations 2039.3s (~34 min). Environment steps: 104,000. Artifacts: `models/worldmodels_cma_100k.npz` and `models/worldmodels_cma_100k_memory.pth`.*

---

### 9. Unified Benchmark: 10 Deterministic + 30 Stochastic Episodes

> **Historical, superseded by [§18](#18-v2-unified-re-benchmark--every-architecture-under-one-ruler).** The visual rows
> below are legacy 6-action/no-dash and flow-reward; the RAM rows are 8-action under the
> step-delta RAM reward — the two halves are not comparable (PROJECT_STATUS §4af,
> [`docs/BENCHMARK_PROTOCOL.md`](docs/BENCHMARK_PROTOCOL.md)). Numbers are returns, not pixels.

All Stable-Baselines3 alternatives were systematically benchmarked using identical evaluation criteria (`src/evaluate_benchmark.py --eps 10 --eps-stoch 30`, full episodes, headless, stored in `evals/benchmark_n30_merged.json`):

| Model | Budget | Deterministic Mean | Stochastic n=30 (Mean ± Std / Max) |
| :--- | :---: | :---: | :--- |
| PPO Pure | 100k | 120.80 | 295.51 ± 80.93 / 437.83 |
| PPO + Autoencoder | 100k | 74.77 | 234.27 ± 140.10 / 713.77 |
| PPO CURL | 100k | 226.72 | 320.38 ± 139.19 / 704.05 |
| PPO Hybrid AE+CURL | 100k | 74.74 | 286.14 ± 141.60 / 590.90 |
| PPO SPR | 100k | 254.34 | 259.95 ± 112.75 / 495.76 |
| **PPO + ICM** | 100k | 222.49 | 231.37 ± 94.60 / 402.75 |
| **PPO + ICM + Autoencoder** | 100k | 74.77 | 230.09 ± 99.38 / 394.63 |
| **PPO DrQ-v2** | 100k | 74.92 | 214.82 ± 105.80 / 434.91 |
| **PPO RAM-only (Vision-Free)** | 100k | 61.40 | 392.39 ± 223.91 / 1001.80 |
| **PPO RAM + Geometry (Pits)** | 100k | 61.40 | 521.95 ± 425.36 / **1538.48** |
| **PPO GNN Relational (Entity Graph)** | 100k | 61.40 | 401.11 ± 312.21 / 1311.86 |
| Recurrent PPO | Long-run | 31.74 | 516.80 ± 131.04 / 771.03 |
| ImpalaCNN PPO | 1M | 74.74 | 290.16 ± 161.17 / 686.32 |

> **Scientific Observations:**
> 1. **Deterministic Standard Deviation is 0.00:** Both the environment and policy argmax execution are strictly deterministic.
> 2. **First Goomba Trap (Deterministic Death):** Models in the ~74.7 / ~61.4 deterministic range die deterministically at step 39 due to an incoming Goomba (RAM: dx 164px $\rightarrow$ contact $\rightarrow$ life lost), not a pit. Stochastic exploration is required to reveal true policy capabilities.
> 3. **Stochastic n=30 Sample Efficiency:** Under stochastic exploration, `ram_geo` (521.95), `recurrent` (516.80), and `gnn` (401.11) achieve leading returns, with `ram_geo` reaching a maximum reward of 1538.48.

---

### 10. RAM Memory Map (EUR NTR-A2DP-EUR) and `reward_mode="ram"`
Direct memory variable extraction via `emu.memory` (`src/ram_state.py`, discovery tool in `src/ram_search.py`). Notice that US memory addresses (TASVideos/DataCrystal) **do not apply** to the European ROM:

| Address (EUR) | Variable | Status |
| :--- | :--- | :---: |
| `0x0209DC00` u8 | Lives (decrements from 5 to 4 on death; cf. AR code `2209DC00`) | ✅ Verified |
| `0x02098240` / `0x020DCFA0` u32 | Camera absolute X (deadzone filtered) | ✅ Verified |
| `0x0209AE9C` u32 | Horizontal activity odometer | ✅ Verified |
| `0x021C1904`... s32 | Velocity mirrors (±6144 = ±1.5 px/frame in 20.12 fixed point) | ✅ Verified |
| `0x021C1890` +`0x44/0x60/0x68` | **Mario Object**: type `0x1C`, A=Y (jump arc, floor baseline -480px), B=X | ✅ Verified |
| Linked list at `obj+0x38` | **Circular linked list of active entities** (enemies link upon approach) | ✅ Verified |
| `RamState.enemies()` | `[{type, dx, dy}]` in px — Goomba verified: 164px $\rightarrow$ contact $\rightarrow$ life lost | ✅ Verified |
| `0x020DC968` u32 | Stage timer in 20.12 fixed point (398.3 HUD equivalent) | ✅ Verified |
| `0x021C1908` s32 | Vertical velocity Y-vel (0.0 on ground, parabolas during jump) | ✅ Verified |
| `0x020DCF27` u8 | Stage Clear Flag (transitions 0 -> 1 on flagpole descent / castle entry) | ✅ Verified |
| `0x020A703C` u32 | Complementary vertical position | 🧪 Experimental |

**Validation (RAM Telemetry vs Optical Flow):** Across identical 39-step rollouts, accumulated progress correlation is **0.91**, verifying the `RAM_PX_PER_UNIT = 1/4096` scaling factor. Death detection via RAM lives occurs **3 frames earlier** than pixel template matching (which triggers on the black game-over screen).

**Usage:** `MarioNdsEnv(..., reward_mode="ram")` uses RAM camera progress and life counters for reward/termination while retaining visual observation tensors. **The default is `"ram"` since the 4s unification** (both arms score the same reward; only the observation differs); `"flow"` is the legacy opt-in kept for reproducing the June-era runs.

---

### 11. Vision-Free Reinforcement Learning (NES/Gym-Retro Style)
`src/ram_env.py` (`MarioRamEnv`): Pure vector observation `Box(17)` directly from RAM (zero pixels, zero CNN processing):
`[x, y, vx, vy, on_ground, lives, time, cam_x + 3 * (dx, dy, type)]` (coordinates relative to episode reset, dynamic entities sorted by distance).

```bash
python src/train_ram.py --timesteps 100000 --num-envs 2 --run-id ram_ppo_100k
```
*Results: 102,400 actual steps completed in 2725s (45 min, 36.7 fps on 2 envs), yielding stochastic return **392.39 ± 223.91 / max 1001.80** — matching top visual methods with zero convolutional operations.*

---

### 12. Level Geometry Extraction via ROM Parsing (Pits, Walls, Spawns)
NSMB DS stage binary files are stored in `course/X##_#.bin` and `course/X##_#_bgdat.bin` inside the ROM (`src/course.py`, parsed via `ndspy`):
* `Blocks[5]`: 20-byte player entrance vectors $(x, y)$ in pixels.
* `Blocks[6]`: 12-byte sprite definitions $(type, x, y)$ in tiles.
* `_bgdat.bin`: Ground and wall tile objects $(obj, tileset, x, y, w, h)$.

Cross-validation for World 1-1 (`A01_1`): entrance at (80, 464)px; floor row at 30 ($-480$px); pit at tile 30; Goomba spawn at tile 24 ($384$px, matching RAM detection at $365$px).
`MarioRamEnv(geo=True)` appends 6 binary pit flags (`pit_ahead`, columns +1 to +6, expanding observation space to `Box(23)`):

```bash
python src/train_ram.py --timesteps 100000 --num-envs 2 --geo --run-id ram_geo_100k
```
*Evaluated performance: Stochastic return **521.95 ± 425.36 / max 1538.48**.*

---

### 13. Relational Graph Neural Network (Pure-Torch MeanMPNN)
`src/graph_env.py` models the environment as an entity graph: 14 nodes (Mario + $\le 5$ enemies + $\le 8$ static ROM geometry rectangles) with 8 node features each `[dx, dy, w, h, is_mario, is_enemy, is_static, type_norm]` + 8-dim global state vector + binary node mask (`Box(134)`).
`src/gnn_extractor.py` performs 2-layer masked mean message passing followed by global mean pooling:

```bash
python src/train_gnn.py --timesteps 100000 --num-envs 2 --run-id gnn_100k
```
*Evaluated performance: Stochastic return **401.11 ± 312.21 / max 1311.86**.*

---

### 14. Physics-Informed (PINN) World Model — Fast Training + Real-Time Play
Ported in methodology from [`PedroM2626/smw-pinn`](https://github.com/PedroM2626/smw-pinn) (Super Mario World) to **New Super Mario Bros. DS**, built on the RAM-telemetry stack. A **Hard-Residual PINN** world model embeds the engine's exact discrete integration `x_{t+1}=x_t+v_{x,t+1}/16` (verified on real data) into the computation graph, learning only the un-modelled force/contact residual. The historical single-world study reported sample-efficiency results, but the current metrics JSON belongs to a later checkpoint. Its kinematic residual is structurally constrained; one-step accuracy does not establish accurate multi-step rollouts (see PROJECT_STATUS §4ax). The following commands describe the historical single-world pipeline (with three upgrades: a discovered **dash action** (`X`), a **probabilistic `logvar` head** the planner can be pessimistic about, and a **tilemap A\* jump-reachability planner**):

```bash
# Historical retraining overwrites models/pinn_pool.npz and evals/pinn_worldmodel_metrics.json.
python src/train_pinn_world_model.py --transitions 3500 --epochs 350 --sample-efficiency   # Stage 1: world model
python src/train_pinn_policy.py --timesteps 200000 --n-envs 8                              # Stage 2: Dyna-PPO in imagination
python src/eval_pinn_realtime.py --controller reactive --render                            # Stage 3: real-time on console (A*+reflex)
python src/tilemap_planner.py                                                             # A* feasibility proof (stage is completable)
```

**Real-time console results** (World 1-1; the flagpole is at 4,032 px and the last solid tile column ends at 4,256 px — the first is what `level_cleared` fires on): the dash unlock **doubles** reach, and with ROM **wall/pipe perception** the reflex + A\* planner now **clears the stage end to end**: `reactive` reaches **4,021 px of 4,032 px in 5/5 episodes** ([`evals/pinn_realtime_eval.json`](evals/pinn_realtime_eval.json)); the clip at the top uses a different, genetic controller. The historical PINN learned arms stop short — CEM-MPC peaks at 1,510 px, PPO+Reflex at 1,139 px, pixel PPO at 120.8 px — and the imagination PPO (2.5 ms/frame, >400 FPS) also runs live. The **tilemap A\*** proves the stage is **geometrically feasible** (4 pits, max 3 tiles, all within a running jump — the true pit census measured against the game's own physics, five slope ramps the static classes miscounted as pits notwithstanding). The barrier that had to be broken sat at the **pipe + dense block-staircase** just after it: a standstill jump on a narrow surface goes straight up (`vx=0`) so Mario oscillates until the **stage timer** expires — direct in-game evidence (rendered frame + velocity trace) is in [`media/nsmb_pipe_top_timesup.png`](media/nsmb_pipe_top_timesup.png). The legacy reflex layer clears it by taking off from the edge with dash speed; the later genetic policy also clears 1-1 under its evaluated start (section 15). Full methodology + honest limits: **[`docs/WORLD_MODEL_PINN.md`](docs/WORLD_MODEL_PINN.md)**. Clips: `media/pinn_mpc_run.avi`, `media/nsmb_dashboard_clear.mp4`.

---

### 15. Compact Neuroevolution (Genetic Algorithm) — Zero-Gradient 100% Clear in 206 Steps
Direct policy search via an elitist Genetic Algorithm ($P=24$, top-4 elite, Gaussian mutation $\sigma=0.15$) operating on an ultra-compact MLP (23 inputs $\to$ 32 tanh $\to$ 8 actions, only **1,032 parameters** / 11.6 KB).
By replacing gradient descent and value-function bootstrapping with pure episodic progress fitness ($f = \max_t x_t$), the policy cleared World 1-1 at Generation 12 (29.9 min) and reached **206 steps** in the recorded evaluation (fewer than the 245-step legacy baseline). Evaluated deterministically from the same savestate ($N=5$), it achieves **100% clear rate (5/5)**; these repeated starts do not establish robustness or absence of catastrophic forgetting:

```bash
python tools/train_neuroevolution.py --generations 25 --pop-size 24 --elite 4 --out-model out/genetic_experiment.npz --out-log out/genetic_experiment.json
python tools/eval_neuroevolution.py --model models/genetic_policy.npz --episodes 5 --out out/repeat_genetic_w11.json
```
*Evaluated performance: Deterministic **4,020.0 px (100% clear 5/5, 206 steps)** ([`evals/eval_genetic_w11.json`](evals/eval_genetic_w11.json), clip at [`media/nsmb_w11_genetic_clear.mp4`](media/nsmb_w11_genetic_clear.mp4)).*

---

### 16. Implicit Quantile Networks (IQN) — Quantile Distributional RL
Implements continuous quantile distributional RL (Dabney et al., 2018) via a 64-frequency cosine embedding $\phi(\tau)$ interacting with an observation encoder $\psi(s) \in \mathbb{R}^{128}$ (45,448 parameters). Trained on live DeSmuME under the simple potential maximum reward ($r_t = \max(0, x_t - x_{\text{max\_so\_far}})/16.0$):
First level clear achieved at **6.33 minutes** (Episode 82, step 8,388, $4,023.8\text{ px}$), reaching the top of the flagpole ($4,032.0\text{ px}$) during training:

```bash
python tools/train_iqn.py --total-steps 20000 --batch-size 64
python tools/eval_iqn.py --model models/iqn_policy.pt --episodes 5
```
*Evaluated performance: Peak training progress **4,032.0 px (Clear)**, greedy evaluation peak **2,913.0 px (72.2%)** ([`evals/eval_iqn_w11.json`](evals/eval_iqn_w11.json)).*

---

### 17. Rainbow DQN & Pure Potential Maximum Reward
Combines all six extensions of Rainbow (Hessel et al., AAAI 2018): Double Q-learning, Prioritized Experience Replay (PER, $\alpha=0.6, \beta_0=0.4 \to 1.0$), Dueling network, multi-step returns ($n=3, \gamma=0.99$), C51 categorical distribution (51 atoms over $[-2, 16]$), and factorized NoisyLinear exploration layers (204,054 parameters).
Under the pure potential maximum reward, Rainbow achieved **3,850.9 px** (95.8% of stage) in training (16.4 min) and maintains a rock-solid deterministic greedy performance of **2,996.8 px** (74.5%) across all 5 evaluation runs without on-policy policy collapse:

```bash
python tools/train_rainbow.py --total-steps 20000 --batch-size 64
python tools/eval_rainbow.py --model models/rainbow_policy.pt --episodes 5
```
*Evaluated performance: Peak training progress **3,850.9 px**, greedy evaluation **2,996.8 px** across 5/5 runs ([`evals/eval_rainbow_w11.json`](evals/eval_rainbow_w11.json)). Full comparative study across PPO, Rainbow, IQN, and GA in [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) §4aq.*

---

### 18. v2 Unified Re-Benchmark — every architecture under one ruler

The historical tables (§6, §9) mixed two action tables (6-action legacy without
a dash, 8-action v2) and three rewards (flow, step-delta RAM, potential), and
reported returns rather than distance. They cannot rank architectures. This
section re-trains **every historical architecture** from scratch under one
protocol and measures it with one evaluator (2026-11-01, PROJECT_STATUS §4az).

**Protocol (identical for every arm).**

| Item | Setting |
| :--- | :--- |
| Course / start | World 1-1, the reference savestate (rebuildable from the ROM, §4ba; flagpole at 4,032 px) |
| Actions | v2, 8 actions (X dash, A jump), frameskip 8 |
| Reward | simple potential: $r_t=\max(0,x_t-\max_{s<t}x_s)/16 + 10\cdot\text{clear} - 1\cdot\text{death}$ |
| Episode end | clear, death, timer, 1,000-step cap, or stall (< 2.5 px progress over 30 steps) |
| Budget | 100,000 env steps per arm, 4 parallel emulators. Seed 0 for every arm; seeds 1–2 for five arms (CURL, ICM+AE, Transformer, NatureCNN, RAM-23); the IMPALA+CURL arm has one seed |
| PPO hyper-parameters | shared, not tuned per arm: lr 2.5e-4, n_steps 256, batch 64, 4 epochs, γ 0.99, GAE 0.95, clip 0.2, entropy 0.01 |
| Checkpoints | `best` = weights at the training max-x record; `final` = weights after 100k steps; both evaluated |
| Evaluation | 3 deterministic (argmax) episodes + 30 stochastic episodes (3 seed blocks × 10, seeds 100/200/300) |
| Metric | max X reached (px), clears, termination; mean ± sample sd (ddof 1) and Student-t 95% CI half-width |
| Provenance | every eval and training JSON carries a `provenance` block |

The 15 gradient-trained arms reproduce the historical model classes: the June
visual checkpoints were all `RecurrentPPO` + `CnnLstmPolicy` (LSTM 256, critic
LSTM), verified from each checkpoint's `policy_class`, so the visual arms are
RecurrentPPO with the respective extractor or auxiliary loss; `mario_impala`
was feed-forward PPO and stays so. The two World Models arms reuse the June V
encoders (`models/autoencoder.pth` for GA, the hybrid AE+CURL encoder of
`models/ppo_hybrid_ae_curl_100k.zip` for CMA) and re-train M and C; their
memory-collection frames count against the 100k budget. These encoders, like the
other June visual binaries, were removed from Git in 4ag. Without them a clone cannot
re-run the World Models arms, nor the three arms built on `models/autoencoder.pth`
(`rppo_ae`, `rppo_icm_ae` frozen; `rppo_hybrid` fine-tuned). Both files are published,
with SHA-256 checksums, in the [`encoders-v1` release](https://github.com/PedroM2626/nsmbds-rl/releases/tag/encoders-v1):
`gh release download encoders-v1 -R PedroM2626/nsmbds-rl -D models`, then
`sha256sum -c SHA256SUMS` inside `models/`. Earlier potential-reward
policies (4ao–4at) are re-measured with the same evaluator as references,
not re-trained.

**Results** (generated by `tools/rebench_table.py` from `evals/rebench/*.json`;
`pytest tests/test_rebench.py` fails if this block and the JSONs disagree):

<!-- rebench-table:begin -->
| Arm | Obs | Ckpt | Train best x (px) | Det x (px) / end | Stoch n=30 mean ± sd [95% CI] | Stoch max | Stoch clears |
| :--- | :---: | :---: | ---: | :--- | :--- | ---: | ---: |
| RecurrentPPO CnnLstm (= June "PPO Pure" / "Recurrent PPO") | pixels | best | 4,032.0 | 88.0 / stall | 1,204.5 ± 864.0 [±323] | 4,023.2 | 1/30 |
| RecurrentPPO CnnLstm (= June "PPO Pure" / "Recurrent PPO") | pixels | final | 4,032.0 | 1,250.5 / death | 1,210.2 ± 764.8 [±286] | 2,913.7 | 0/30 |
| RecurrentPPO + frozen Autoencoder | pixels | best | 4,032.0 | 1,250.5 / death | 1,068.9 ± 790.6 [±295] | 2,895.3 | 0/30 |
| RecurrentPPO + frozen Autoencoder | pixels | final | 4,032.0 | 1,250.5 / death | 1,096.8 ± 949.1 [±354] | 4,016.4 | 1/30 |
| RecurrentPPO + CURL | pixels | best | 4,032.0 | 1,250.5 / death | 1,157.3 ± 821.8 [±307] | 3,618.3 | 0/30 |
| RecurrentPPO + CURL | pixels | final | 4,032.0 | 1,250.5 / death | 1,665.5 ± 794.5 [±297] | 4,032.0 | 1/30 |
| RecurrentPPO + Hybrid AE+CURL | pixels | best | 4,032.0 | 336.5 / death | 1,234.0 ± 968.4 [±362] | 3,458.5 | 0/30 |
| RecurrentPPO + Hybrid AE+CURL | pixels | final | 4,032.0 | 336.5 / death | 1,193.6 ± 777.9 [±290] | 3,450.1 | 0/30 |
| RecurrentPPO + SPR | pixels | best | 4,032.0 | 1,250.5 / death | 1,058.3 ± 595.4 [±222] | 2,684.7 | 0/30 |
| RecurrentPPO + SPR | pixels | final | 4,032.0 | 1,250.5 / death | 1,091.6 ± 746.4 [±279] | 2,892.8 | 0/30 |
| RecurrentPPO + DrQ random shifts | pixels | best | 4,032.0 | 1,250.5 / death | 991.6 ± 572.0 [±214] | 2,556.1 | 0/30 |
| RecurrentPPO + DrQ random shifts | pixels | final | 4,032.0 | 1,250.5 / death | 1,126.3 ± 606.0 [±226] | 2,681.0 | 0/30 |
| RecurrentPPO + ICM | pixels | best | 4,032.0 | 1,250.5 / death | 1,234.7 ± 870.8 [±325] | 3,608.6 | 0/30 |
| RecurrentPPO + ICM | pixels | final | 4,032.0 | 1,250.5 / death | 1,501.2 ± 890.0 [±332] | 3,614.2 | 0/30 |
| RecurrentPPO + ICM + Autoencoder | pixels | best | 4,028.7 | 1,250.5 / death | 1,528.5 ± 1,026.5 [±383] | 4,032.0 | 1/30 |
| RecurrentPPO + ICM + Autoencoder | pixels | final | 4,028.7 | 1,250.5 / death | 1,063.2 ± 952.2 [±356] | 3,614.9 | 0/30 |
| RecurrentPPO IMPALA + CURL | pixels | best | 4,032.0 | 1,250.5 / death | 1,478.0 ± 911.9 [±340] | 4,030.6 | 1/30 |
| RecurrentPPO IMPALA + CURL | pixels | final | 4,032.0 | 4,028.0 / clear | 1,827.0 ± 1,155.1 [±431] | 4,024.5 | 3/30 |
| Causal Transformer IMPALA + SPR | pixels | best | 4,032.0 | 336.5 / death | 1,210.7 ± 685.6 [±256] | 2,912.6 | 0/30 |
| Causal Transformer IMPALA + SPR | pixels | final | 4,032.0 | 1,250.5 / death | 1,322.4 ± 820.2 [±306] | 3,249.8 | 0/30 |
| Causal Transformer IMPALA + SPR | pixels | best (seed 0) | 4,025.7 | 336.5 / death | 1,017.6 ± 574.9 [±215] | 2,579.6 | 0/30 |
| Causal Transformer IMPALA + SPR | pixels | best (seed 1) | 4,024.6 | 1,250.5 / death | 1,057.9 ± 659.8 [±246] | 2,681.1 | 0/30 |
| PPO ImpalaCNN (feedforward) | pixels | best | 4,032.0 | 1,250.5 / death | 1,248.7 ± 901.0 [±336] | 4,025.7 | 1/30 |
| PPO ImpalaCNN (feedforward) | pixels | final | 4,032.0 | 1,250.5 / death | 1,519.7 ± 1,057.1 [±395] | 3,640.5 | 0/30 |
| PPO NatureCNN (feedforward) | pixels | best | 4,032.0 | 1,250.5 / death | 1,317.3 ± 768.5 [±287] | 3,614.2 | 0/30 |
| PPO NatureCNN (feedforward) | pixels | final | 4,032.0 | 1,250.5 / death | 1,854.3 ± 924.3 [±345] | 3,642.9 | 0/30 |
| PPO RAM-only MLP (17-d) | RAM 17 | best | 4,032.0 | 1,250.5 / death | 1,165.5 ± 747.4 [±279] | 3,618.2 | 0/30 |
| PPO RAM-only MLP (17-d) | RAM 17 | final | 4,032.0 | 336.5 / death | 1,238.8 ± 821.0 [±307] | 3,239.6 | 0/30 |
| PPO RAM + Geometry MLP (23-d) | RAM 23 | best | 4,032.0 | 336.5 / death | 1,580.7 ± 1,136.2 [±424] | 4,032.0 | 2/30 |
| PPO RAM + Geometry MLP (23-d) | RAM 23 | final | 4,032.0 | 1,250.5 / death | 1,583.1 ± 892.8 [±333] | 4,019.0 | 1/30 |
| PPO GNN MeanMPNN (entity graph) | graph | best | 4,032.0 | 336.5 / death | 1,272.0 ± 775.9 [±290] | 3,232.0 | 0/30 |
| PPO GNN MeanMPNN (entity graph) | graph | final | 4,032.0 | 1,250.5 / death | 1,278.0 ± 810.9 [±303] | 3,248.4 | 0/30 |
| World Models V+M+C, GA | pixels | best | 4,028.0 | 353.9 / death | n/a (argmax) | — | — |
| World Models V+M+C, sep-CMA-ES | pixels | best | 4,032.0 | 1,250.5 / death | n/a (argmax) | — | — |
| Neuroevolution MLP (4ao, ref.) | RAM 23 | ref | — | 4,020.0 / clear | n/a (argmax) | — | — |
| IQN (4ap, ref.) | RAM 23 | ref | — | 2,913.0 / death | n/a (argmax) | — | — |
| Rainbow DQN (4aq, ref.) | RAM 23 | ref | — | 2,996.8 / death | n/a (argmax) | — | — |
| PPO RAM MLP (4ar, ref.) | RAM 23 | ref | — | 336.5 / death | 936.1 ± 605.6 [±226] | 2,681.6 | 0/30 |
| PPO NatureCNN (4as, ref.) | pixels | ref | — | 88.0 / stall | 936.8 ± 474.5 [±177] | 1,722.5 | 0/30 |
| PPO IMPALA (4at, ref.) | pixels | ref | — | 1,250.5 / death | 1,154.0 ± 852.2 [±318] | 3,607.9 | 0/30 |
| Visual GA CNN (4at, ref.) | pixels | ref | — | 2,566.5 / death | n/a (argmax) | — | — |

Training-seed robustness (`final` checkpoints, 30 sampled episodes per seed):

| Arm | Seeds | Stoch mean per seed (px) | Across seeds: mean ± sd (px) | Stoch clears | Argmax end per seed |
| :--- | :---: | :--- | :--- | ---: | :--- |
| RecurrentPPO + CURL | 3 | 1,665.5 / 1,046.1 / 926.5 | 1,212.7 ± 396.7 | 1/90 | 1,251 death / 1,251 death / 1,251 death |
| RecurrentPPO + ICM + Autoencoder | 2 | 1,063.2 / 1,173.1 | 1,118.2 ± 77.7 | 1/60 | 1,251 death / 336 death |
| Causal Transformer IMPALA + SPR | 2 | 1,322.4 / 1,251.4 | 1,286.9 ± 50.2 | 0/60 | 1,251 death / 1,251 death |
| PPO NatureCNN (feedforward) | 3 | 1,854.3 / 1,762.8 / 2,523.4 | 2,046.8 ± 415.3 | 7/90 | 1,251 death / 336 death / 1,251 death |
| PPO RAM + Geometry MLP (23-d) | 3 | 1,583.1 / 1,355.2 / 1,239.0 | 1,392.5 ± 175.0 | 1/90 | 1,251 death / 1,251 death / 1,251 death |
<!-- rebench-table:end -->

`Train best x` is the highest X any training episode reached. "n/a (argmax)"
marks controllers that have no action distribution to sample (World Models,
the GA, and the Q-learners); they are reported deterministically only.

**What the measurements show.** (Numbers recomputed from `evals/rebench/` on
2026-11-15; PROJECT_STATUS §4bd lists what changed since the first write-up.)

1. **Reaching the flagpole once during training is not learning to clear.**
   All 14 PPO/RecurrentPPO arms touched the flagpole during training
   (first clear between step 8,808 and step 51,700), but their seed-0
   stochastic policies clear 0–3 of 30 episodes: 12 clears in 840 episodes over
   the 28 checkpoints. Over all checkpoints including the extra seeds the
   maximum is 5 of 30 (PPO NatureCNN, seed 2, `final`).
2. **The argmax policies converge to two failure points.** Of the 28 seed-0
   checkpoints, 21 die deterministically at 1,250.5 px (step 89) and 5 at
   336.5 px (step 36); one stalls at 88.0 px. The only gradient-trained
   deterministic clear is RecurrentPPO IMPALA + CURL (`final`, 4,028.0 px in 209
   steps). For two checkpoints the mechanism was traced
   (`evals/collapse_trace_*.json`, `tools/trace_collapse.py`): NatureCNN
   seed 2 `best` picks the dash-jump action on 89 of 89 steps, lands at
   1,056.0 px and takes off straight into the pit at ~1,216–1,248 px; IMPALA+CURL
   `final` picks LEFT three times (steps 52, 59, 60), lands at 1,042.9 px
   instead, and its next jump clears that pit. Two checkpoints do not
   establish why the other 26 fail.
3. **The architectures are mostly not separable.** The seed-0 stochastic means
   span 991.6–1,854.3 px, and 23 of 28 checkpoint intervals contain the grand
   mean (1,313.9 px). Training-seed variance is large: the seed means of PPO
   NatureCNN are 1,854 / 1,763 / 2,523 px (sd 415 px, 95% CI half-width
   about 1,030 px for the mean). Against CURL and RAM-23 its three seed means
   differ with Welch p = 0.066 and 0.096, which is not significant at 0.05
   and uncorrected for the comparisons. Only five arms have 2–3 seeds; the
   IMPALA+CURL arm, the one deterministic gradient clear, has one. The
   historical claims that SPR beats CURL and DrQ (§6 note 3) and that
   RAM+Geometry leads (§9 note 3) are not reproduced as separations.
4. **`best` is not better than `final`.** The training max-x record is a
   lucky exploratory episode: the `final` checkpoint has the higher stochastic
   mean in 12 of 14 seed-0 arms.
5. **The World Models argmax clears depended on the stored first frame.**
   Measured first (4az) with the reference savestate's stored, miscoloured
   first frame, GA cleared in 248 steps and sep-CMA-ES in 233. When only the
   first pixel observation is rendered by the core instead (4bb), both die:
   GA at 353.9 px (34 steps) and sep-CMA-ES at 1,250.5 px (82 steps). The
   table above shows the current numbers. These controllers were evolved in
   an environment that served the stored frame at every reset, so their
   trajectories were fitted to it. They have no sampled test, and no other
   start was measured. The 4ao genetic MLP (RAM observations) still clears in
   206 steps.
6. **The references reproduce.** The genetic MLP (4,020.0 px clear), IQN
   (2,913.0 px), Rainbow (2,996.8 px) and the visual GA (2,566.5 px) match their
   published deterministic values under this evaluator. IQN's three argmax
   replays are not identical (its quantile fractions are sampled); the first is
   reported.
7. **The causal transformer trained to 100k steps once its attention backward
   was fixed.** The 4az runs diverged to NaN at 29,584 and 26,916 logged steps.
   Autograd anomaly mode located the first NaN in
   `ScaledDotProductEfficientAttentionBackward0`, the CUDA memory-efficient
   attention kernel; a run with only the windowed training pass and no dropout
   still diverged (18,408 steps), and adding the plain `math` attention
   backend let seeds 0 and 1 finish (`src/transformer_policy.py`,
   `tests/test_transformer_window.py`). Their stochastic means are 1,322.4 and
   1,251.4 px (`final`), 0 clears in 120 sampled episodes. The 4az rows
   marked "(seed 0/1)" are the diverged runs. The three changes (windowed
   pass, no dropout, math backend) were made together, so which of them is
   necessary was not isolated beyond "the first two alone were not enough".

**Not in the table.** NE-Dreamer ran in a separate environment
(`.venv-nedreamer`: torch 2.8.0+cu126, torchrl 0.9.2, tensordict 0.9.1,
hydra-core 1.3.2) with the v2 env (`NEDREAMER_MARIO_V2=1`) and
`env.action_repeat=1`; the vendored config's `action_repeat: 4` would have run
only a quarter of the real steps, and how the historical row was launched is
not recorded. The training run ended with a DeSmuME access violation inside
`desmume_cycle` after 480 episodes and 97,752 env steps. Its episode log
(`out/rebench/nedreamer/run_episodes.jsonl`) records 101 cleared episodes
*during training*, with a sampling policy and an exploration schedule, so it
does not compare with the 30-episode evaluations above. No checkpoint was
saved, so no argmax or sampled evaluation under this protocol exists, and its
`metrics.jsonl` stops at step 21,438 for a reason not identified. DreamerV3 via
SheepRL (§5) is not installed (`import sheeprl` fails). Both remain
historical-only rows.

**Reference state vs ROM-built state.** The table was measured on the
reference 1-1 savestate. On the state rebuilt from the ROM (§4ba, §4bb), 34 of
these 39 evaluations are identical episode by episode, including every RAM and
graph arm. Five pixel evaluations differ (PPO NatureCNN `best`/`final`,
the 4as NatureCNN reference, IMPALA+CURL `best`/`final`; 1 to 17 of 33
episodes each). The built state is outcome-equivalent, not bit-identical:
RAM observations differ slightly in the camera term from step 16 and a few
HUD pixels from step 18. The ROM-built measurements are in `evals/rebench_rom/`
and `evals/rom_state_equivalence.json`.

**Limits.** These are seed-0 results (two to three seeds for five arms)
under shared, untuned hyper-parameters on a single start state, at a 100k
budget. The RAM arms use
the 30-step stall rule, while the earlier potential-reward RAM scripts
(4ao–4ar) used 25. Training seeds were fixed, but bit-exact reproduction of
training was not tested, and GPU kernels and subprocess timing may vary. The
recorded argmax replays were identical (except IQN); the sampled blocks are
seeded.

```powershell
# one arm: train, then evaluate both checkpoints
.venv\Scripts\python.exe tools\train_rebench.py --arm rppo_curl --timesteps 100000 --num-envs 4
.venv\Scripts\python.exe tools\eval_rebench.py --arm rppo_curl --which best
.venv\Scripts\python.exe tools\eval_rebench.py --arm rppo_curl --which final
# World Models arms
.venv\Scripts\python.exe tools\train_rebench_worldmodels.py --variant cma
.venv\Scripts\python.exe tools\eval_rebench.py --arm wm_cma
# every arm, 6 in parallel (logs in out\rebench\logs), then the table
.venv\Scripts\python.exe tools\run_rebench.py --parallel 6 --timesteps 100000 --num-envs 4
.venv\Scripts\python.exe tools\rebench_table.py
```

---

## 💾 Experiment Management (MLOps)

### Run Versioning
Unique experiment runs are versioned via `--run-id`, configuring model checkpoints and unifying MLflow metric namespaces:
```bash
python src/train.py --run-id "experiment_icm_alpha" --use-icm
```

### Checkpoint Resumption
Graceful interruption handlers capture `SIGINT` (Ctrl+C) to save model state prior to termination. To resume training preserving global timesteps and learning rate decay schedules:
```bash
python src/train.py --timesteps 1000000 --resume "models/experiment_icm_alpha"
```

### Qualitative Evaluation
To execute deterministic or stochastic policy rollouts:
```bash
python src/evaluate.py --model "models/experiment_icm_alpha.zip" --stochastic
```

### Metric Observability
All metrics (extrinsic reward, intrinsic curiosity, rollout lengths, loss curves) are logged to local SQLite tracking databases:
```bash
mlflow ui
```
Navigate to `http://localhost:5000` to inspect comparative metric runs and parameter sweeps.

---

## 🙏 Acknowledgments

* **NE-Dreamer** — the `nedreamer/` package vendored in this repository is based on
  [**corl-team/nedreamer**](https://github.com/corl-team/nedreamer) (Bredis, Balagansky,
  Gavrilov, Rakhimov), which itself builds on
  [**NM512/r2dreamer**](https://github.com/NM512/r2dreamer).
  It is included here as a first-class part of the codebase (not a git submodule) for
  the NSMB-DS `configs/env/marionds.yaml` experiments; all credit for the original
  NE-Dreamer design and implementation goes to its authors (see `nedreamer/LICENSE`).
* **New Super Mario Bros. (DS)** is © Nintendo. This project uses ROM telemetry for
  research only.
