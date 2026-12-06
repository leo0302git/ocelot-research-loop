"""Run bounded Codex-guided OCELOT experiments, resuming from on-disk state."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from battery import start_guard
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path(__file__).resolve().parent
CANDIDATE = RESEARCH / "candidate"
RUNS = ROOT / "experiments/runs"
BEST = ROOT / "experiments/best"
PYTHON = ROOT / ".venv/bin/python"
MODEL = "gpt-6.2-astra"
EDITABLE = ("model.py", "config.json")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def snapshot(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in EDITABLE:
        shutil.copy2(CANDIDATE / name, destination / name)


def restore(source):
    for name in EDITABLE:
        shutil.copy2(source / name, CANDIDATE / name)


def usage_totals(prefix=None):
    totals = {"input_tokens": 0, "cached_input_tokens": 0,
              "cache_write_input_tokens": 0, "output_tokens": 0}
    pattern = f"{prefix}*/agent.json" if prefix else "*/agent.json"
    for path in RUNS.glob(pattern):
        usage = json.loads(path.read_text()).get("usage", {})
        for name in totals:
            totals[name] += usage.get(name, 0)
    return totals


def cost_yuan(usage, series, yuan_per_million):
    if series != "v2":
        return (usage["input_tokens"] + usage["output_tokens"]) * yuan_per_million / 1_000_000
    plain = usage["input_tokens"] - usage["cached_input_tokens"] - usage["cache_write_input_tokens"]
    if plain < 0:
        raise ValueError("cached input exceeds total input")
    return (plain * 3.6 + usage["cached_input_tokens"] * 0.36
            + usage["cache_write_input_tokens"] * 4.5 + usage["output_tokens"] * 18) / 1_000_000


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def run_training(run_dir, pilot, timeout, stage="full", epochs_override=None):
    command = [str(PYTHON), str(RESEARCH / "experiment.py"), "--run-dir", str(run_dir)]
    if pilot:
        command.append("--pilot")
    if stage != "full":
        command.extend(("--stage", stage))
    if epochs_override is not None:
        command.extend(("--epochs-override", str(epochs_override)))
    with (run_dir / "train.log").open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            result = process.wait(timeout=timeout)
        except KeyboardInterrupt:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            raise
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError(f"training exceeded {timeout} seconds")
    if result:
        raise RuntimeError(f"training exited {result}; see {run_dir / 'train.log'}")
    name = "screen_metrics.json" if stage == "screen" else "metrics.json"
    return json.loads((run_dir / name).read_text())


def agent_turn(run_dir, best_run, best_score, target_score, timeout, prefix=None, series="v1"):
    base = (ROOT / ".secrets/baseurl").read_text().strip()
    if "://" not in base:
        base = "https://" + base
    base = base.rstrip("/")
    if not urlsplit(base).path or urlsplit(base).path == "/":
        base += "/v1"
    key = (ROOT / ".secrets/apikey").read_text().strip()
    if not key:
        raise RuntimeError("empty API key")
    recent = []
    prefix = prefix or ("pilot-" if run_dir.name.startswith("pilot-") else "run-")
    for decision in sorted(RUNS.glob(f"{prefix}*/decision.json"))[-8:]:
        record = json.loads(decision.read_text())
        item = {"run": decision.parent.name, "score": record.get("score"),
                "accepted": record.get("accepted"), "hypothesis": record.get("hypothesis")}
        metrics_path = decision.parent / "metrics.json"
        if not metrics_path.exists():
            metrics_path = decision.parent / "screen_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text())
            item.update(BC_f1=metrics["scores"]["BC"]["f1"], TC_f1=metrics["scores"]["TC"]["f1"],
                        threshold=metrics["best_threshold"], train_seconds=metrics["train_seconds"])
        recent.append(item)
    agenda = ("representation and backbone", "tissue context or joint prediction",
              "augmentation and optimization", "loss and postprocessing")
    v2_instruction = (
        f"Read ../PLAN_v2.md. This turn's exploration family is {agenda[(int(run_dir.name.split('-')[-1]) - 1) % len(agenda)]}. "
        "You may add optional augment, build_optimizer, or build_scheduler hooks in model.py; "
        "config.json can change input size, learning rate, training duration, TTA, and peak extraction. "
        "The supervisor screens for 8 epochs, then extends promising candidates to config epochs (30 by default). "
        "Keep the official train/validation split and point-scoring protocol fixed. "
        if series == "v2" else "After prior cell-only changes, investigate tissue context or loss design as well as model changes. "
    )
    prompt = (
        "You are the OCELOT research agent. Read AGENTS.md, ../context.md, ../experiment.py, and the latest evidence at "
        f"{best_run / 'metrics.json'} and {best_run / 'val_cases.json'}. "
        f"The best validation mF1 is {best_score:.4f}. "
        f"Recent experiments: {json.dumps(recent, ensure_ascii=False)}. "
        f"Aim for validation mF1 >= {target_score:.2f}. Avoid repeating a tested change; "
        f"{v2_instruction}"
        "Form one falsifiable hypothesis and edit only model.py and/or config.json. "
        "The fixed trainer handles training and official scoring after this turn. "
        "Do not run training or read the test split or credentials. "
        "Return the hypothesis, exact change, and expected effect as JSON."
    )
    command = ["codex"] + (["--search"] if series == "v2" else []) + ["exec", "--ignore-user-config", "--ephemeral", "--json",
               "--sandbox", "workspace-write", "--model", MODEL,
               "--config", 'model_provider="research_gateway"',
               "--config", 'model_providers.research_gateway.name="Research Gateway"',
               "--config", "model_providers.research_gateway.base_url=" + json.dumps(base),
               "--config", 'model_providers.research_gateway.env_key="RESEARCH_API_KEY"',
               "--config", 'model_providers.research_gateway.wire_api="responses"',
               "--cd", str(CANDIDATE), "--output-schema", str(RESEARCH / "proposal.schema.json"), prompt]
    environment = os.environ.copy()
    environment["RESEARCH_API_KEY"] = key
    process = subprocess.Popen(command, cwd=CANDIDATE, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except KeyboardInterrupt:
        os.killpg(process.pid, signal.SIGTERM)
        process.communicate()
        raise
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise RuntimeError(f"agent exceeded {timeout} seconds")
    if process.returncode:
        (run_dir / "agent_error.log").write_text(stderr.replace(key, "[REDACTED]"))
        raise RuntimeError(f"agent exited {process.returncode}; see agent_error.log")
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    final = [event.get("item", {}).get("text") for event in events
             if event.get("item", {}).get("type") == "agent_message"]
    if not final:
        raise RuntimeError("agent returned no final message")
    answer = json.loads(final[-1])
    if set(answer) != {"hypothesis", "change", "expected_effect"}:
        raise RuntimeError("agent response does not match schema")
    if key in json.dumps(answer):
        raise RuntimeError("agent response contains an API credential")
    usage = [event.get("usage", {}) for event in events if event.get("type") == "turn.completed"]
    return answer, usage[-1] if usage else {}


def on_ac_power():
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def main():
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1, help="Agent iterations after the baseline")
    parser.add_argument("--hours", type=float, default=24, help="Wall-time limit for this invocation")
    parser.add_argument("--pilot", action="store_true", help="Tiny end-to-end integration run")
    parser.add_argument("--agent-timeout", type=int, default=600)
    parser.add_argument("--train-timeout", type=int, default=7200)
    parser.add_argument("--max-input-tokens", type=int, help="Optional extra cap for this run type")
    parser.add_argument("--budget-yuan", type=float, default=1000)
    parser.add_argument("--yuan-per-million", type=float, default=36)
    parser.add_argument("--target-score", type=float, default=0.70)
    parser.add_argument("--series", choices=("v1", "v2"), default="v1")
    parser.add_argument("--screen-epochs", type=int, default=8)
    parser.add_argument("--screen-margin", type=float, default=0.015)
    args = parser.parse_args()
    if (args.iterations < 0 or args.hours <= 0 or args.budget_yuan <= 0 or
            args.yuan_per_million <= 0 or not 0 < args.target_score <= 1 or
            args.screen_epochs <= 0 or args.screen_margin < 0 or
            (args.max_input_tokens is not None and args.max_input_tokens <= 0)):
        parser.error("invalid iteration, time, budget, token cap, or target")
    if not args.pilot and args.series == "v1" and not on_ac_power():
        raise SystemExit("Connect AC power before a full research run.")
    if args.series == "v2" and not args.pilot:
        start_guard()
    RUNS.mkdir(parents=True, exist_ok=True)
    state_name = ("state_v2_pilot.json" if args.pilot else "state_v2.json") if args.series == "v2" else ("state_pilot.json" if args.pilot else "state.json")
    state_path = ROOT / "experiments" / state_name
    prefix = ("v2-pilot-" if args.pilot else "v2-run-") if args.series == "v2" else ("pilot-" if args.pilot else "run-")
    best_dir = BEST / (("v2-pilot" if args.pilot else "v2") if args.series == "v2" else ("pilot" if args.pilot else "full"))
    deadline = time.monotonic() + args.hours * 3600
    if state_path.exists():
        state = json.loads(state_path.read_text())
        restore(Path(state["best_run"]) / "candidate")
        snapshot(best_dir)
    else:
        run_dir = RUNS / f"{prefix}0000-baseline"
        run_dir.mkdir(exist_ok=True)
        if (run_dir / "candidate").exists():
            restore(run_dir / "candidate")
        else:
            snapshot(run_dir / "candidate")
        screen_metrics = None
        if args.series == "v2":
            screen_path = run_dir / "screen_metrics.json"
            screen_metrics = (json.loads(screen_path.read_text()) if screen_path.exists()
                              else run_training(run_dir, args.pilot, args.train_timeout, "screen", args.screen_epochs))
        metrics_path = run_dir / "metrics.json"
        metrics = (json.loads(metrics_path.read_text()) if metrics_path.exists()
                   else run_training(run_dir, args.pilot, args.train_timeout))
        snapshot(best_dir)
        state = {"iteration": 0, "best_score": metrics["scores"]["mF1"],
                 "best_run": str(run_dir), "input_tokens": 0, "output_tokens": 0}
        if screen_metrics is not None:
            state["screen_best_score"] = screen_metrics["scores"]["mF1"]
        save_json(state_path, state)
        print(f"baseline mF1={state['best_score']:.4f}", flush=True)
    state.update(usage_totals(prefix))
    save_json(state_path, state)
    stop_reason = "iterations"
    for _ in range(args.iterations):
        if state["best_score"] >= args.target_score:
            print("Target validation mF1 reached.", flush=True)
            stop_reason = "target"
            break
        if time.monotonic() >= deadline:
            stop_reason = "time"
            break
        if not args.pilot and args.series == "v1" and not on_ac_power():
            print("Power disconnected; stopped before the next run.", flush=True)
            stop_reason = "power"
            break
        index = state["iteration"] + 1
        run_dir = RUNS / f"{prefix}{index:04d}"
        run_dir.mkdir(exist_ok=True)
        restore(best_dir)
        try:
            agent_path = run_dir / "agent.json"
            candidate_dir = run_dir / "candidate"
            if agent_path.exists() and all((candidate_dir / name).exists() for name in EDITABLE):
                restore(candidate_dir)
                answer = json.loads(agent_path.read_text())["answer"]
                print(f"resuming run {index} after agent turn", flush=True)
            else:
                usage = usage_totals()
                spent = cost_yuan(usage, args.series, args.yuan_per_million)
                reserve = 20 if args.series == "v2" else 300_000 * args.yuan_per_million / 1_000_000
                if spent + reserve > args.budget_yuan:
                    print(f"Budget guard reached: spent about ¥{spent:.2f}.", flush=True)
                    stop_reason = "budget"
                    break
                if (args.max_input_tokens is not None and
                        state["input_tokens"] + 300_000 > args.max_input_tokens):
                    print("Input-token cap reached; stopped before the next agent turn.", flush=True)
                    stop_reason = "token_cap"
                    break
                snapshot(run_dir / "before")
                remaining = max(1, int(deadline - time.monotonic()))
                answer, usage = agent_turn(run_dir, Path(state["best_run"]), state["best_score"], args.target_score,
                                           min(args.agent_timeout, remaining), prefix, args.series)
                snapshot(candidate_dir)
                save_json(agent_path, {"model": MODEL, "answer": answer, "usage": usage})
                state.update(usage_totals(prefix))
                save_json(state_path, state)
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                print(f"run {index}: wall-time limit reached; resume later", flush=True)
                stop_reason = "time"
                break
            screen_score = None
            promoted = True
            if args.series == "v2":
                screen_path = run_dir / "screen_metrics.json"
                screen = (json.loads(screen_path.read_text()) if screen_path.exists()
                          else run_training(run_dir, args.pilot, min(args.train_timeout, remaining),
                                            "screen", args.screen_epochs))
                screen_score = screen["scores"]["mF1"]
                promoted = (screen_score >= state["screen_best_score"] - args.screen_margin
                            or index % 4 == 0)
                state["screen_best_score"] = max(state["screen_best_score"], screen_score)
            score = None
            accepted = False
            if promoted:
                remaining = max(1, int(deadline - time.monotonic()))
                metrics_path = run_dir / "metrics.json"
                metrics = (json.loads(metrics_path.read_text()) if metrics_path.exists()
                           else run_training(run_dir, args.pilot, min(args.train_timeout, remaining)))
                score = metrics["scores"]["mF1"]
                accepted = score > state["best_score"]
                if accepted:
                    restore(candidate_dir)
                    snapshot(best_dir)
                    state.update(best_score=score, best_run=str(run_dir))
            save_json(run_dir / "decision.json", {"accepted": accepted, "score": score,
                                                    "screen_score": screen_score, "promoted": promoted,
                                                    "hypothesis": answer["hypothesis"]})
            print(f"run {index}: screen={screen_score} mF1={score} accepted={accepted}", flush=True)
        except KeyboardInterrupt:
            stop_reason = "interrupted"
            print(f"run {index}: paused; resume from saved checkpoint", flush=True)
            break
        except TimeoutError as error:
            print(f"run {index}: {error}; resume later", flush=True)
            stop_reason = "training_timeout"
            break
        except Exception as error:
            save_json(run_dir / "decision.json", {"accepted": False, "error": str(error)})
            print(f"run {index}: {error}", flush=True)
            state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
            if args.series == "v2" and state["consecutive_failures"] >= 3:
                stop_reason = "failures"
        else:
            state["consecutive_failures"] = 0
        finally:
            restore(best_dir)
        state["iteration"] = index
        state.update(usage_totals(prefix))
        save_json(state_path, state)
        if stop_reason == "failures":
            print("Three consecutive failed runs; stopping for inspection.", flush=True)
            break
    usage = usage_totals()
    spent = cost_yuan(usage, args.series, args.yuan_per_million)
    print(f"best mF1={state['best_score']:.4f}; API estimate ¥{spent:.2f}/{args.budget_yuan:.2f}", flush=True)
    if args.series == "v2" and not args.pilot and args.iterations > 0 and stop_reason in {"target", "budget", "time", "iterations"}:
        result = subprocess.run([str(PYTHON), str(RESEARCH / "final_eval.py"),
                                 "--run-dir", state["best_run"],
                                 "--output-dir", str(ROOT / "experiments/final_v2")], cwd=ROOT)
        if result.returncode:
            print(f"Final test failed with exit code {result.returncode}.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Paused.", flush=True)
