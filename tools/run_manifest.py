#!/usr/bin/env python
"""Run per-component verification manifests for the AC Plugins umbrella repo.

Usage:
    python tools/run_manifest.py --all
    python tools/run_manifest.py <component-dir>

With --all (or no argument), reads verify/manifest.json at the umbrella root
and runs every component listed there. With a component directory argument,
runs only that component's .pi/verify-manifest.json.

Each check runs with cwd set to the component directory. Relative executable
paths in a check command are resolved against the component directory.
Results are written to verify-results.json at the umbrella root.
Manifests are never modified.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOP_MANIFEST = ROOT / "verify" / "manifest.json"
RESULTS_PATH = ROOT / "verify-results.json"


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_command(command, component_dir):
    if not command:
        return command
    cmd = list(command)
    exe = cmd[0]
    # Resolve relative executable paths (e.g. build\Release\...) against the
    # component directory. Bare names such as cmake/python/pwsh are left alone.
    if ("\\" in exe or "/" in exe) and not Path(exe).is_absolute():
        exe_path = component_dir / exe
        cmd[0] = str(exe_path)
    return cmd


def run_check(check, component_dir):
    check_id = check.get("id", "<unknown>")
    command = check.get("command", [])
    timeout_ms = check.get("timeoutMs")
    timeout_s = (timeout_ms / 1000.0) if timeout_ms else None
    expected = check.get("expected", {}) or {}
    expected_exit = expected.get("exitCode")
    expected_stdout = expected.get("stdoutIncludes", []) or []

    cwd_value = check.get("cwd", ".")
    if cwd_value and cwd_value != ".":
        cwd = component_dir / cwd_value
    else:
        cwd = component_dir

    resolved = resolve_command(command, component_dir)
    start = time.time()
    result = {
        "id": check_id,
        "command": resolved,
        "cwd": str(cwd),
        "timeoutMs": timeout_ms,
        "exitCode": None,
        "durationSec": None,
        "stdout": "",
        "stderr": "",
        "ok": False,
        "reason": "",
    }
    try:
        proc = subprocess.run(
            resolved,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        result["exitCode"] = proc.returncode
        result["stdout"] = proc.stdout or ""
        result["stderr"] = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        result["reason"] = f"timeout after {timeout_ms} ms"
        result["stdout"] = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        result["stderr"] = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    except OSError as exc:
        result["reason"] = f"failed to launch: {exc}"
    finally:
        result["durationSec"] = round(time.time() - start, 3)

    if not result["reason"]:
        if expected_exit is not None and result["exitCode"] != expected_exit:
            result["reason"] = f"exit code {result['exitCode']} != expected {expected_exit}"
        else:
            missing = [s for s in expected_stdout if s not in result["stdout"]]
            if missing:
                result["reason"] = "stdout missing: " + ", ".join(repr(s) for s in missing)
    result["ok"] = not result["reason"]
    return result


def last_stdout_line(stdout):
    lines = [line.rstrip() for line in (stdout or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def run_component(comp_id, comp_dir, manifest_rel):
    comp_dir = Path(comp_dir)
    manifest_path = comp_dir / manifest_rel
    print(f"== {comp_id}: {manifest_path}")
    data = load_json(manifest_path)
    checks = data.get("checks", [])
    results = []
    passed = 0
    for check in checks:
        res = run_check(check, comp_dir)
        results.append(res)
        label = f"{comp_id}/{res['id']}"
        if res["ok"]:
            passed += 1
            print(f"[OK] {label} rc={res['exitCode']} ({res['durationSec']}s) :: {last_stdout_line(res['stdout'])}")
        else:
            detail = res["reason"] or f"rc={res['exitCode']}"
            tail = last_stdout_line(res["stdout"]) or last_stdout_line(res["stderr"])
            print(f"[FAIL] {label} rc={res['exitCode']} ({res['durationSec']}s) :: {detail} :: {tail}")
    total = len(checks)
    status = "PASS" if passed == total else "FAIL"
    print(f"[{status}] {comp_id}: {passed}/{total} checks passed")
    return {
        "id": comp_id,
        "path": str(comp_dir),
        "manifest": str(manifest_path),
        "manifestId": data.get("manifestId"),
        "passed": passed,
        "total": total,
        "checks": [
            {k: v for k, v in r.items() if k not in ("stdout", "stderr")}
            | {
                "stdoutTail": (r["stdout"] or "")[-4000:],
                "stderrTail": (r["stderr"] or "")[-4000:],
            }
            for r in results
        ],
    }


def collect_components(args):
    # Positional component dir argument.
    positional = [a for a in args if not a.startswith("-")]
    if positional:
        comp_dir = Path(positional[0])
        if not comp_dir.is_absolute():
            # Resolve relative to the umbrella root first, then cwd.
            candidate = ROOT / positional[0]
            comp_dir = candidate if candidate.exists() else Path(positional[0]).resolve()
        return [(comp_dir.name, comp_dir, ".pi/verify-manifest.json")]
    data = load_json(TOP_MANIFEST)
    components = []
    for entry in data.get("components", []):
        comp_dir = ROOT / entry["path"]
        components.append((entry["id"], comp_dir, entry.get("manifest", ".pi/verify-manifest.json")))
    return components


def main(argv):
    args = argv[1:]
    components = collect_components(args)
    component_results = []
    total_passed = 0
    total_checks = 0
    for comp_id, comp_dir, manifest_rel in components:
        result = run_component(comp_id, comp_dir, manifest_rel)
        component_results.append(result)
        total_passed += result["passed"]
        total_checks += result["total"]

    overall = "ALL_PASS" if total_passed == total_checks else "SOME_FAILED"
    output = {
        "schema": "ac-verify-manifest/v1",
        "overall": overall,
        "passed": total_passed,
        "total": total_checks,
        "components": component_results,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"{overall}: {total_passed}/{total_checks} checks passed")
    print(f"Results written to {RESULTS_PATH}")
    return 0 if overall == "ALL_PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
