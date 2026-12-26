"""Controlled throughput & parity benchmark: DeSmuME vs DeSmuME (skip_render) vs NooDS (PyNDS).

Runs every emulator configuration in its own subprocess (obeying AGENTS.md's
one-DeSmuME-per-process rule) on live World 1-1 gameplay (200 steps x 8
frameskip = 1,600 frames per worker) and writes measured results + provenance
to `evals/emulator_benchmark.json`.

Usage:
  .venv\\Scripts\\python.exe tools\\bench_emulators.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import paths  # noqa: E402


def _bench_single(backend: str, obs_kind: str, skip_render: bool, steps: int = 200):
    from ram_env import MarioRamEnv
    from dual_obs_env import DualObsEnv

    if obs_kind == "pixels":
        env = DualObsEnv(backend=backend)
    else:
        env = MarioRamEnv(geo=True, backend=backend, skip_render=skip_render)

    obs, _ = env.reset()
    # Warmup 5 steps so caches/JIT/allocations settle
    for _ in range(5):
        obs, _, done, trunc, _ = env.step(4)
        if done or trunc:
            obs, _ = env.reset()

    obs, _ = env.reset()
    t0 = time.perf_counter()
    for _ in range(steps):
        obs, _, done, trunc, info = env.step(4)
        if done or trunc:
            obs, _ = env.reset()
    dt = time.perf_counter() - t0
    frames = steps * env.frameskip
    env.close()
    return {
        "backend": backend,
        "obs_kind": obs_kind,
        "skip_render": skip_render,
        "workers": 1,
        "steps": steps,
        "frames": frames,
        "elapsed_s": round(dt, 4),
        "steps_per_s": round(steps / dt, 2),
        "game_fps": round(frames / dt, 2),
    }


class _WorkerFactory:
    def __init__(self, backend: str, obs_kind: str, skip_render: bool, rank: int, state_path: str):
        self.backend = backend
        self.obs_kind = obs_kind
        self.skip_render = skip_render
        self.rank = rank
        self.state_path = state_path

    def __call__(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        rom = paths.resolve(paths.ROM_REL)
        from ram_env import MarioRamEnv
        from dual_obs_env import DualObsEnv

        if self.backend in ("noods", "melonds"):
            if self.obs_kind == "pixels":
                return DualObsEnv(rom_path=rom, state_path=self.state_path, backend=self.backend)
            return MarioRamEnv(rom_path=rom, state_path=self.state_path, geo=True,
                               backend=self.backend, skip_render=self.skip_render)

        tmp = tempfile.gettempdir()
        tag = f"bench_{self.backend}_{self.obs_kind}_{self.rank}_{os.getpid()}"
        t_rom = os.path.join(tmp, tag + ".nds")
        ext = os.path.splitext(self.state_path)[1]
        t_st = os.path.join(tmp, tag + ext)
        shutil.copy2(rom, t_rom)
        shutil.copy2(self.state_path, t_st)

        if self.obs_kind == "pixels":
            env = DualObsEnv(rom_path=t_rom, state_path=t_st, backend=self.backend)
        else:
            env = MarioRamEnv(rom_path=t_rom, state_path=t_st, geo=True,
                              backend=self.backend, skip_render=self.skip_render)
        inner_close = env.close

        def _close():
            try:
                inner_close()
            finally:
                for f in (t_rom, t_st):
                    try:
                        os.remove(f)
                    except OSError:
                        pass

        env.close = _close
        return env


def _bench_parallel(backend: str, obs_kind: str, skip_render: bool, n_workers: int, steps_per_worker: int = 120):
    from stable_baselines3.common.vec_env import SubprocVecEnv
    if backend == "noods":
        import noods_backend
        state_path = noods_backend.default_noods_state_path(paths.resolve(paths.STATE_REL))
        noods_backend.ensure_noods_state(state_path, paths.resolve(paths.ROM_REL))
    elif backend == "melonds":
        import melonds_backend
        state_path = melonds_backend.default_melonds_state_path(paths.resolve(paths.STATE_REL))
        melonds_backend.ensure_melonds_state(state_path, paths.resolve(paths.ROM_REL))
    else:
        state_path = paths.resolve(paths.STATE_REL)

    vec = SubprocVecEnv([
        _WorkerFactory(backend, obs_kind, skip_render, r, state_path)
        for r in range(n_workers)
    ])
    vec.reset()
    actions = np.full((n_workers,), 4, dtype=np.int64)
    # Warmup
    for _ in range(5):
        vec.step(actions)

    t0 = time.perf_counter()
    for _ in range(steps_per_worker):
        vec.step(actions)
    dt = time.perf_counter() - t0
    vec.close()

    total_steps = steps_per_worker * n_workers
    total_frames = total_steps * 8
    return {
        "backend": backend,
        "obs_kind": obs_kind,
        "skip_render": skip_render,
        "workers": n_workers,
        "steps": total_steps,
        "frames": total_frames,
        "elapsed_s": round(dt, 4),
        "steps_per_s": round(total_steps / dt, 2),
        "game_fps": round(total_frames / dt, 2),
    }


def _verify_parity_genetic(backend: str, skip_render: bool):
    d = np.load(os.path.join(ROOT, "models", "genetic_policy.npz"), allow_pickle=True)
    w1, b1, w2, b2 = d["w1"].copy(), d["b1"].copy(), d["w2"].copy(), d["b2"].copy()
    from ram_env import MarioRamEnv
    env = MarioRamEnv(geo=True, backend=backend, skip_render=skip_render)

    obs, _ = env.reset()
    tot_r = 0.0
    max_x = 0.0
    steps = 0
    cleared = False
    while steps < 500:
        a = int(np.argmax(w2 @ np.tanh(w1 @ obs + b1) + b2))
        obs, r, done, trunc, info = env.step(a)
        tot_r += float(r)
        px = float(info.get("mario_px", 0.0))
        max_x = max(max_x, px)
        steps += 1
        if done or trunc:
            cleared = bool(info.get("level_cleared", False))
            break
    env.close()
    return {
        "policy": "models/genetic_policy.npz",
        "backend": backend,
        "skip_render": skip_render,
        "steps": steps,
        "max_x_px": round(max_x, 4),
        "final_x_px": round(float(info.get("mario_px", 0.0)), 4),
        "total_reward": round(tot_r, 6),
        "cleared": cleared,
    }


def _verify_parity_reflex_skip_render():
    """Verify DeSmuME skip_render=True reproduces the frozen 245-step 1-1 reflex clear exactly."""
    from ram_env import MarioRamEnv
    from tilemap_planner import TilemapAStar
    import eval_pinn_realtime as epr

    env = MarioRamEnv(geo=True, backend="desmume", skip_render=True)
    agent = epr.ReactiveAgent(planner=TilemapAStar(), ram=env.ram)
    agent.reset()
    obs, _ = env.reset()
    tot_r = 0.0
    steps = 0
    while steps < 1000:
        a = agent.act(obs)
        obs, r, done, trunc, info = env.step(a)
        tot_r += float(r)
        steps += 1
        if done or trunc:
            break
    final_x = float(info.get("mario_px", 0.0))
    cleared = bool(info.get("level_cleared", False))
    env.close()

    with open(os.path.join(ROOT, "evals", "pinn_realtime_eval.json"), "r", encoding="utf-8") as f:
        pub = json.load(f)["episodes"][0]
    exact = (
        steps == pub["steps"]
        and abs(tot_r - pub["total_reward"]) < 1e-9
        and abs(final_x - pub["final_abs_px"]) < 1e-9
        and cleared
    )
    return {
        "steps": steps,
        "published_steps": pub["steps"],
        "total_reward": tot_r,
        "published_reward": pub["total_reward"],
        "final_abs_px": final_x,
        "published_final_abs_px": pub["final_abs_px"],
        "cleared": cleared,
        "exact_match": exact,
    }


def _run_sub(args_list):
    cmd = [sys.executable, os.path.abspath(__file__)] + args_list
    p = subprocess.run(cmd, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("BENCH_JSON:"):
            return json.loads(line[len("BENCH_JSON:"):])
    return {"error": f"subprocess exited with code {p.returncode}", "returncode": p.returncode}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", choices=["single", "parallel", "parity_genetic", "parity_reflex"])
    ap.add_argument("--backend", default="desmume", choices=["desmume", "noods", "melonds"])
    ap.add_argument("--obs", default="ram23", choices=["ram23", "pixels"])
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="all", choices=["all", "desmume", "noods", "melonds"],
                    help="run only one backend and merge into --out if it exists")
    ap.add_argument("--out", default=os.path.join("evals", "emulator_benchmark.json"))
    args = ap.parse_args()

    if args.worker == "single":
        res = _bench_single(args.backend, args.obs, args.skip_render)
        print("\nBENCH_JSON:" + json.dumps(res), flush=True)
        if args.backend == "noods":
            os._exit(0)
        return
    if args.worker == "parallel":
        res = _bench_parallel(args.backend, args.obs, args.skip_render, args.workers)
        print("\nBENCH_JSON:" + json.dumps(res), flush=True)
        if args.backend == "noods":
            os._exit(0)
        return
    if args.worker == "parity_genetic":
        res = _verify_parity_genetic(args.backend, args.skip_render)
        print("\nBENCH_JSON:" + json.dumps(res), flush=True)
        if args.backend == "noods":
            os._exit(0)
        return
    if args.worker == "parity_reflex":
        res = _verify_parity_reflex_skip_render()
        print("\nBENCH_JSON:" + json.dumps(res), flush=True)
        return

    # Ensure NooDS / melonDS 1-1 savestates exist before timing benchmarks
    if args.only in ("all", "noods"):
        import noods_backend
        noods_state = noods_backend.default_noods_state_path(paths.resolve(paths.STATE_REL))
        if not os.path.exists(noods_state):
            print(f"Building NooDS 1-1 savestate from ROM -> {noods_state} ...")
            t0 = time.perf_counter()
            noods_backend.ensure_noods_state(noods_state, paths.resolve(paths.ROM_REL))
            print(f"Built in {time.perf_counter() - t0:.2f}s")
    if args.only in ("all", "melonds"):
        import melonds_backend
        melonds_state = melonds_backend.default_melonds_state_path(paths.resolve(paths.STATE_REL))
        if not os.path.exists(melonds_state):
            print(f"Building melonDS 1-1 savestate from ROM -> {melonds_state} ...")
            t0 = time.perf_counter()
            melonds_backend.ensure_melonds_state(melonds_state, paths.resolve(paths.ROM_REL))
            print(f"Built in {time.perf_counter() - t0:.2f}s")

    single_jobs = [
        ("desmume_ram_baseline",    "desmume", ["--worker", "single", "--backend", "desmume", "--obs", "ram23"]),
        ("desmume_ram_skip_render", "desmume", ["--worker", "single", "--backend", "desmume", "--obs", "ram23", "--skip-render"]),
        ("desmume_pixels",          "desmume", ["--worker", "single", "--backend", "desmume", "--obs", "pixels"]),
        ("noods_ram_full",          "noods",   ["--worker", "single", "--backend", "noods",   "--obs", "ram23"]),
        ("noods_ram_skip_render",   "noods",   ["--worker", "single", "--backend", "noods",   "--obs", "ram23", "--skip-render"]),
        ("noods_pixels",            "noods",   ["--worker", "single", "--backend", "noods",   "--obs", "pixels"]),
        ("melonds_ram",             "melonds", ["--worker", "single", "--backend", "melonds", "--obs", "ram23", "--skip-render"]),
        ("melonds_pixels",          "melonds", ["--worker", "single", "--backend", "melonds", "--obs", "pixels"]),
    ]

    parallel_jobs = [
        ("desmume_ram_baseline_4w",    "desmume", ["--worker", "parallel", "--backend", "desmume", "--obs", "ram23",  "--workers", "4"]),
        ("desmume_ram_skip_render_4w", "desmume", ["--worker", "parallel", "--backend", "desmume", "--obs", "ram23",  "--workers", "4", "--skip-render"]),
        ("desmume_pixels_4w",          "desmume", ["--worker", "parallel", "--backend", "desmume", "--obs", "pixels", "--workers", "4"]),
        ("noods_ram_skip_render_4w",   "noods",   ["--worker", "parallel", "--backend", "noods",   "--obs", "ram23",  "--workers", "4", "--skip-render"]),
        ("noods_ram_skip_render_8w",   "noods",   ["--worker", "parallel", "--backend", "noods",   "--obs", "ram23",  "--workers", "8", "--skip-render"]),
        ("noods_pixels_4w",            "noods",   ["--worker", "parallel", "--backend", "noods",   "--obs", "pixels", "--workers", "4"]),
        ("noods_pixels_8w",            "noods",   ["--worker", "parallel", "--backend", "noods",   "--obs", "pixels", "--workers", "8"]),
        ("melonds_ram_4w",             "melonds", ["--worker", "parallel", "--backend", "melonds", "--obs", "ram23",  "--workers", "4", "--skip-render"]),
        ("melonds_ram_8w",             "melonds", ["--worker", "parallel", "--backend", "melonds", "--obs", "ram23",  "--workers", "8", "--skip-render"]),
        ("melonds_pixels_4w",          "melonds", ["--worker", "parallel", "--backend", "melonds", "--obs", "pixels", "--workers", "4"]),
        ("melonds_pixels_8w",          "melonds", ["--worker", "parallel", "--backend", "melonds", "--obs", "pixels", "--workers", "8"]),
    ]

    existing = {}
    if args.only != "all" and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            existing = json.load(f)

    single_res = dict(existing.get("single_process", {}))
    print("=== Single-Process Throughput (200 steps x 8 frameskip) ===")
    for name, b, job in single_jobs:
        if args.only != "all" and b != args.only:
            continue
        r = _run_sub(job)
        single_res[name] = r
        if "error" in r:
            print(f"  {name:28s} | ERROR: {r['error']}")
        else:
            print(f"  {name:28s} | {r['steps_per_s']:7.2f} steps/s | {r['game_fps']:7.2f} game-fps")

    parallel_res = dict(existing.get("parallel_subproc", {}))
    print("\n=== Parallel SubprocVecEnv Throughput (120 steps/worker x 8 frameskip) ===")
    for name, b, job in parallel_jobs:
        if args.only != "all" and b != args.only:
            continue
        r = _run_sub(job)
        parallel_res[name] = r
        if "error" in r:
            print(f"  {name:28s} | ERROR: {r['error']}")
        else:
            print(f"  {name:28s} | {r['steps_per_s']:7.2f} steps/s | {r['game_fps']:7.2f} game-fps")

    print("\n=== Parity Checks ===")
    parity_reflex = existing.get("parity", {}).get("desmume_skip_render_reflex")
    if args.only in ("all", "desmume"):
        parity_reflex = _run_sub(["--worker", "parity_reflex"])
        if "error" in parity_reflex:
            print(f"  DeSmuME skip_render=True vs 1-1 reflex contract: ERROR {parity_reflex['error']}")
        else:
            print(f"  DeSmuME skip_render=True vs 1-1 reflex contract: exact={parity_reflex['exact_match']} "
                  f"(steps={parity_reflex['steps']}, final_x={parity_reflex['final_abs_px']:.4f})")

    parity_genetic = dict(existing.get("parity", {}).get("genetic_policy_w11", {}))
    for name, b, job in [
        ("desmume_baseline",    "desmume", ["--worker", "parity_genetic", "--backend", "desmume"]),
        ("desmume_skip_render", "desmume", ["--worker", "parity_genetic", "--backend", "desmume", "--skip-render"]),
        ("noods_full",          "noods",   ["--worker", "parity_genetic", "--backend", "noods"]),
        ("noods_skip_render",   "noods",   ["--worker", "parity_genetic", "--backend", "noods", "--skip-render"]),
        ("melonds",             "melonds", ["--worker", "parity_genetic", "--backend", "melonds", "--skip-render"]),
    ]:
        if args.only != "all" and b != args.only:
            continue
        r = _run_sub(job)
        parity_genetic[name] = r
        if "error" in r:
            print(f"  genetic_policy on {name:20s}: ERROR {r['error']}")
        else:
            print(f"  genetic_policy on {name:20s}: steps={r['steps']:3d}, max_x={r['max_x_px']:7.2f}, cleared={r['cleared']}")

    from eval_provenance import collect
    import importlib.metadata
    payload = {
        "benchmark": "emulator_acceleration_w11",
        "single_process": single_res,
        "parallel_subproc": parallel_res,
        "parity": {
            "desmume_skip_render_reflex": parity_reflex,
            "genetic_policy_w11": parity_genetic,
        },
        "provenance": collect(
            rom=paths.ROM_REL,
            state=paths.STATE_REL,
            extra={"pynds": importlib.metadata.version("pynds")},
        ),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
