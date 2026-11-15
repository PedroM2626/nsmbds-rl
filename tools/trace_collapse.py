"""Trace a checkpoint's argmax run and sampled runs on 1-1 into one JSON (4bd).

Backs the 4bc claims about the deterministic collapse (action shares, touchdowns,
the pit-2 flight, the stochastic detour) with committed numbers instead of
scratch prints.

  .venv\\Scripts\\python.exe tools\\trace_collapse.py --model models\\rebench\\ppo_naturecnn_s2_best.zip \\
        --algo ppo --out evals\\collapse_trace_ppo_naturecnn_s2_best.json
  .venv\\Scripts\\python.exe tools\\trace_collapse.py --model models\\rebench\\rppo_impala_curl_final.zip \\
        --algo rppo --out evals\\collapse_trace_rppo_impala_curl_final.json

argmax:  per step x, y, vertical speed, action, on-ground flag and (feed-forward
         only) the policy's probabilities; the touchdown steps (air -> ground).
sampled: --stoch-eps episodes with torch/numpy seeds 100+k, per-episode max x,
         steps and clear; for every episode that passes 2,000 px, the actions
         taken while x is inside --window.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import rebench_common as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--algo", choices=["ppo", "rppo"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--stoch-eps", type=int, default=30)
    ap.add_argument("--window", type=float, nargs=2, default=(950.0, 1350.0))
    ap.add_argument("--state", default=rc.paths.STATE_REL)
    args = ap.parse_args()

    env = rc.make_env("pixels", state=args.state)        # emulator first (AGENTS.md)
    base = env.unwrapped
    import torch
    from ram_env import YVEL_ADDR
    if args.algo == "rppo":
        from sb3_contrib import RecurrentPPO as Algo
    else:
        from stable_baselines3 import PPO as Algo
    model = Algo.load(args.model, device="cpu")
    recurrent = args.algo == "rppo"

    def probs_of(obs):
        t = torch.as_tensor(obs, device="cpu").unsqueeze(0)
        if t.ndim == 4 and t.shape[-1] == 1:
            t = t.permute(0, 3, 1, 2)
        with torch.no_grad():
            return model.policy.get_distribution(t).distribution.probs[0].numpy()

    def episode(deterministic, record):
        obs, info = env.reset()
        lstm, start = None, np.ones((1,), dtype=bool)
        rows, actions, xs = [], [], []
        prev_ground = bool(base._last_on_ground)
        touchdowns = []
        for step in range(args.max_steps):
            p = None if recurrent else probs_of(obs)
            if recurrent:
                a, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=deterministic)
                start = np.zeros((1,), dtype=bool)
            else:
                a, _ = model.predict(obs, deterministic=deterministic)
            a = int(a)
            obs, r, done, trunc, info = env.step(a)
            x = float(info.get("mario_px", 0.0))
            ground = bool(base._last_on_ground)
            if record:
                st = base.ram.poll()
                rows.append({"step": step, "x": round(x, 2), "y": round(st["mario_A"] / 4096.0, 2),
                             "vy": round(base._s32read(YVEL_ADDR) / 4096.0, 3), "action": a,
                             "on_ground": ground,
                             **({} if p is None else {"probs": [round(float(v), 4) for v in p]})})
            if ground and not prev_ground:
                touchdowns.append({"step": step, "x": round(x, 1)})
            prev_ground = ground
            actions.append(a)
            xs.append(x)
            if done or trunc:
                break
        term = ("clear" if info.get("level_cleared") else "death" if info.get("died")
                else "timeout" if info.get("timeout") else "stall" if len(actions) < args.max_steps
                else "step_cap")
        return {"steps": len(actions), "max_x_px": max(xs), "final_x_px": xs[-1], "termination": term,
                "cleared": bool(info.get("level_cleared", False)), "actions": actions, "xs": xs,
                "rows": rows, "touchdowns": touchdowns}

    arg = episode(True, True)
    counts = Counter(arg["actions"])
    out = {
        "model": args.model.replace("\\", "/"), "algo": args.algo, "state": args.state.replace("\\", "/"),
        "argmax": {k: arg[k] for k in ("steps", "max_x_px", "final_x_px", "termination", "cleared",
                                       "touchdowns", "rows")},
        "argmax_action_counts": {str(k): v for k, v in sorted(counts.items())},
        "argmax_action_share": {str(k): round(v / len(arg["actions"]), 4) for k, v in sorted(counts.items())},
    }
    if not recurrent:
        P = np.array([r["probs"] for r in arg["rows"]])
        out["argmax_mean_probs"] = [round(float(v), 4) for v in P.mean(axis=0)]
    lo, hi = args.window
    out["argmax_actions_in_window"] = [[s, round(x, 1), a] for s, (x, a) in
                                        enumerate(zip(arg["xs"], arg["actions"])) if lo <= x <= hi]

    stoch = []
    for k in range(args.stoch_eps):
        np.random.seed(100 + k)
        torch.manual_seed(100 + k)
        e = episode(False, False)
        rec = {"seed": 100 + k, "steps": e["steps"], "max_x_px": e["max_x_px"], "termination": e["termination"],
               "cleared": e["cleared"], "action_counts": {str(a): n for a, n in sorted(Counter(e["actions"]).items())}}
        if e["max_x_px"] > 2000.0:
            rec["actions_in_window"] = [[s, round(x, 1), a] for s, (x, a) in
                                         enumerate(zip(e["xs"], e["actions"])) if lo <= x <= hi]
        stoch.append(rec)
    out["sampled"] = stoch
    out["sampled_summary"] = {"n": len(stoch), "mean_max_x_px": float(np.mean([s["max_x_px"] for s in stoch])),
                              "clears": sum(s["cleared"] for s in stoch),
                              "past_2000px": sum(s["max_x_px"] > 2000.0 for s in stoch)}
    env.close()
    from eval_provenance import collect
    out["provenance"] = collect(rom=rc.paths.ROM_REL, state=args.state, extra={"model": args.model})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    a = out["argmax"]
    print(f"argmax {a['max_x_px']:.1f} px {a['termination']} {a['steps']} steps; share {out['argmax_action_share']}; "
          f"sampled {out['sampled_summary']} -> {args.out}")


if __name__ == "__main__":
    main()
