"""Independent OCELOT loop: detailed validation feedback, scalar test feedback."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit
from battery import start_guard


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
CANDIDATE = HERE / "candidate"
RUNS = ROOT / "experiments/fable/runs"
BEST = ROOT / "experiments/fable/best"
STATE = ROOT / "experiments/fable/state.json"
PYTHON = ROOT / ".venv/bin/python"
MODEL = "claude-fable-5"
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


def usage_totals():
    totals = {key: 0 for key in ("input_tokens", "cached_input_tokens",
                                  "cache_write_input_tokens", "output_tokens")}
    for path in RUNS.glob("*/agent.json"):
        usage = json.loads(path.read_text()).get("usage", {})
        for key in totals:
            totals[key] += usage.get(key, 0)
    return totals


def cost_yuan(usage):
    plain = usage["input_tokens"] - usage["cached_input_tokens"] - usage["cache_write_input_tokens"]
    assert plain >= 0
    return (plain * 32 + usage["cached_input_tokens"] * 32
            + usage["cache_write_input_tokens"] * 64 + usage["output_tokens"] * 160) / 1_000_000


def run_command(command, log_path, timeout):
    with log_path.open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            raise
    if code:
        raise RuntimeError(f"command exited {code}; see {log_path}")


def train_and_score(run, pilot, train_timeout, test_timeout):
    metrics = run / "metrics.json"
    if not metrics.exists():
        command = [str(PYTHON), str(HERE / "experiment.py"), "--run-dir", str(run)]
        if pilot:
            command.append("--pilot")
        run_command(command, run / "train.log", train_timeout)
    test = run / "test_score.json"
    if not test.exists() and not pilot:
        run_command([str(PYTHON), str(HERE / "score_test.py"), "--run-dir", str(run)],
                    run / "test.log", test_timeout)
    if not pilot and not test.exists():
        raise RuntimeError(f"test scorer produced no result for {run.name}")
    return json.loads(metrics.read_text()), json.loads(test.read_text())["mF1"] if test.exists() else None


def agent_sandbox():
    # The agent sees only validation evidence and scalar test scores.
    denied_reads = (ROOT / "data", ROOT / "archive", ROOT / ".secrets",
                    ROOT / "experiments/runs", ROOT / "experiments/interim_test_v2",
                    ROOT / "experiments/final_v2", ROOT / "experiments/v3", ROOT / "experiments/opus",
                    ROOT / "research_opus", ROOT / "research_v3/candidate", ROOT / "research/candidate")
    rules = ["(version 1)", "(allow default)"]
    rules += [f'(deny file-read* (subpath "{path}"))' for path in denied_reads]
    rules.append(f'(deny file-write* (subpath "{ROOT}"))')
    rules.append(f'(allow file-write* (subpath "{CANDIDATE}"))')
    return "\n".join(rules)


def agent_turn(run, state, timeout):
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
    decisions = sorted(RUNS.glob("fable-run-*/decision.json"))
    for path in decisions[-8:]:
        record = json.loads(path.read_text())
        recent.append({"run": path.parent.name, "val_mF1": record.get("val_mF1"),
                       "test_mF1": record.get("test_mF1"), "accepted": record.get("accepted"),
                       "hypothesis": record.get("hypothesis")})
    best = Path(state["best_run"])
    latest = decisions[-1].parent if decisions else best
    prompt = (
        "You are the independent Fable OCELOT research agent. Use only this line's experimental history. Read AGENTS.md, ../PLAN.md, "
        "../context.md, ../experiment.py, and the detailed validation evidence at "
        f"{best / 'metrics.json'} and {best / 'val_cases.json'}. "
        f"Also read the latest completed run's validation evidence at {latest / 'metrics.json'} "
        f"and {latest / 'val_cases.json'} when those files exist. "
        f"The current best has validation mF1={state['best_val_mF1']:.5f} and "
        f"test mF1={state['best_test_mF1']:.5f}. "
        f"Recent experiments (test feedback is one aggregate number only): {json.dumps(recent)}. "
        "Aim to exceed published test mF1 0.7262, then reach 0.75. "
        "Use validation cases and class/organ metrics to diagnose errors. Use the test mF1 only as "
        "a scalar check of whether the change generalizes. Do not seek test examples, labels, "
        "per-class test metrics, or hidden test artifacts. "
        "You may search the web. Form one falsifiable hypothesis and edit only model.py and/or "
        "config.json. The fixed supervisor will train, choose a threshold on validation, and "
        "score both splits. Do not run training or read credentials. "
        "Verify the proposed edit is present on disk before returning hypothesis, exact change, and expected effect as JSON."
    )
    command = ["/usr/bin/sandbox-exec", "-p", agent_sandbox(), "codex", "--search", "exec",
               "--ignore-user-config", "--ephemeral", "--json", "--sandbox", "danger-full-access",
               "--config", 'approval_policy="never"',
               "--config", 'shell_environment_policy.exclude=["RESEARCH_API_KEY"]',
               "--model", MODEL,
               "--config", 'model_provider="research_gateway"',
               "--config", 'model_providers.research_gateway.name="Research Gateway"',
               "--config", "model_providers.research_gateway.base_url=" + json.dumps(base),
               "--config", 'model_providers.research_gateway.env_key="RESEARCH_API_KEY"',
               "--config", 'model_providers.research_gateway.wire_api="responses"',
               "--cd", str(CANDIDATE), "--output-schema", str(HERE / "proposal.schema.json"), prompt]
    environment = os.environ.copy()
    environment["RESEARCH_API_KEY"] = key
    process = subprocess.Popen(command, cwd=CANDIDATE, env=environment,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        os.killpg(process.pid, signal.SIGTERM)
        process.communicate()
        raise
    if process.returncode:
        (run / "agent_error.log").write_text(stderr.replace(key, "[REDACTED]"))
        raise RuntimeError(f"agent exited {process.returncode}; see agent_error.log")
    events = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    messages = [event.get("item", {}).get("text") for event in events
                if event.get("item", {}).get("type") == "agent_message"]
    if not messages:
        raise RuntimeError("agent returned no final message")
    answer = json.loads(messages[-1])
    if set(answer) != {"hypothesis", "change", "expected_effect"}:
        raise RuntimeError("agent response does not match schema")
    if key in json.dumps(answer):
        raise RuntimeError("agent response contains an API credential")
    usage = [event.get("usage", {}) for event in events if event.get("type") == "turn.completed"]
    return answer, usage[-1] if usage else {}


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--continuous", action="store_true", help="run without round or wall-clock limits")
    parser.add_argument("--hours", type=float, default=72)
    parser.add_argument("--budget-yuan", type=float, default=1000)
    parser.add_argument("--target-score", type=float, default=0.75)
    parser.add_argument("--agent-timeout", type=int, default=900)
    parser.add_argument("--train-timeout", type=int, default=7200)
    parser.add_argument("--test-timeout", type=int, default=3600)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if (args.iterations < 0 or args.hours <= 0 or args.budget_yuan <= 0 or
            not 0 < args.target_score <= 1):
        parser.error("invalid loop limits")
    if not args.pilot:
        start_guard()
    RUNS.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "experiments/fable/state_pilot.json" if args.pilot else STATE
    prefix = "fable-pilot-" if args.pilot else "fable-run-"
    best_dir = BEST / ("pilot" if args.pilot else "full")
    deadline = None if args.continuous else time.monotonic() + args.hours * 3600

    def time_limit(limit):
        if deadline is None:
            return limit
        return max(1, min(limit, int(deadline - time.monotonic())))

    if state_path.exists():
        state = json.loads(state_path.read_text())
        restore(Path(state["best_run"]) / "candidate")
        snapshot(best_dir)
    else:
        run = RUNS / f"{prefix}0000-baseline"
        run.mkdir(exist_ok=True)
        if (run / "candidate").exists():
            restore(run / "candidate")
        else:
            snapshot(run / "candidate")
        metrics, test_score = train_and_score(run, args.pilot, args.train_timeout, args.test_timeout)
        snapshot(best_dir)
        state = {"iteration": 0, "best_run": str(run), "best_val_mF1": metrics["scores"]["mF1"],
                 "best_test_mF1": test_score}
        save_json(state_path, state)
        print(f"baseline val={state['best_val_mF1']:.5f} test={test_score}", flush=True)
    stop_reason = "iterations"
    while args.continuous or state["iteration"] < args.iterations:
        if not args.pilot and state["best_test_mF1"] >= args.target_score:
            stop_reason = "target"
            break
        if deadline is not None and time.monotonic() >= deadline:
            stop_reason = "time"
            break
        index = state["iteration"] + 1
        run = RUNS / f"{prefix}{index:04d}"
        run.mkdir(exist_ok=True)
        restore(best_dir)
        try:
            agent_path = run / "agent.json"
            candidate_dir = run / "candidate"
            if agent_path.exists() and all((candidate_dir / name).exists() for name in EDITABLE):
                restore(candidate_dir)
                answer = json.loads(agent_path.read_text())["answer"]
                print(f"resuming run {index}", flush=True)
            else:
                spent = cost_yuan(usage_totals())
                if spent + 100 > args.budget_yuan:
                    stop_reason = "budget"
                    break
                snapshot(run / "before")
                answer, usage = agent_turn(run, state, time_limit(args.agent_timeout))
                snapshot(candidate_dir)
                save_json(agent_path, {"model": MODEL, "answer": answer, "usage": usage})
            if all((candidate_dir / name).read_bytes() == (run / "before" / name).read_bytes() for name in EDITABLE):
                raise RuntimeError("agent produced no candidate change")
            metrics, test_score = train_and_score(run, args.pilot,
                                                  time_limit(args.train_timeout),
                                                  time_limit(args.test_timeout))
            val_score = metrics["scores"]["mF1"]
            accepted = (test_score > state["best_test_mF1"] if not args.pilot
                        else val_score > state["best_val_mF1"])
            save_json(run / "decision.json", {"hypothesis": answer["hypothesis"],
                       "val_mF1": val_score, "test_mF1": test_score, "accepted": accepted})
            if accepted:
                state.update(best_run=str(run), best_val_mF1=val_score, best_test_mF1=test_score)
                snapshot(best_dir)
            state["consecutive_failures"] = 0
            print(f"run {index}: val={val_score:.5f} test={test_score} accepted={accepted}", flush=True)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            print(f"run {index}: interrupted or timed out; resume later", flush=True)
            stop_reason = "interrupted"
            break
        except Exception as error:
            save_json(run / "decision.json", {"error": str(error), "accepted": False})
            state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
            print(f"run {index}: {error}", flush=True)
            if state["consecutive_failures"] >= 3:
                stop_reason = "failures"
        finally:
            restore(best_dir)
        state["iteration"] = index
        save_json(state_path, state)
        if stop_reason == "failures":
            break
    print(f"stopped: {stop_reason}; best test={state['best_test_mF1']}; "
          f"API estimate ¥{cost_yuan(usage_totals()):.2f}/{args.budget_yuan:.2f}", flush=True)


if __name__ == "__main__":
    main()
