"""Orchestrate Slurm-launched vLLM endpoints + Azure overrides for SMITH."""

import argparse
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
ENDPOINTS = REPO_ROOT / "endpoints"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("launch")

MODELS = {
    "qwen": {
        "provider": "vllm",
        "launch_script": "experiments/launch/isambard_fcalling.sh",
        "litellm_model": "openai/qwen3-32b",
    },
    "gemma3": {
        "provider": "vllm",
        "launch_script": "experiments/launch/isambard_multilingual_lm.sh",
        "litellm_model": "openai/multilingual-lm",
    },
    "kimi": {
        "provider": "azure",
        "litellm_model": "openai/Kimi-K2.5",
    },
    "translategemma": {
        "provider": "vllm",
        "launch_script": "experiments/launch/isambard_translate_lm.sh",
        "litellm_model": "openai/translategemma",
    },
}


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main_lm", choices=["qwen", "gemma3", "kimi"], default=None, help="Main LM role. Omit to skip.")
    parser.add_argument("--multilingual_lm", choices=["qwen", "gemma3", "kimi"], default=None, help="Multilingual LM role. Omit to skip.")
    parser.add_argument("--translate_lm", choices=["translategemma"], default=None, help="Translate model role. Omit to skip; pass 'translategemma' to set up the translate endpoint only.")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds to wait for each vLLM server to come up (after the job starts RUNNING).")
    parser.add_argument("--queue_timeout", type=int, default=-1, help="Seconds to wait for each Slurm job to leave PENDING. -1 = wait forever.")
    parser.add_argument("--job_time", default="4:00:00", help="Slurm --time for each sbatch job (overrides the #SBATCH --time in the script).")
    parser.add_argument("--then", default=None, help="Shell command to run once every endpoint is up and healthchecks pass (e.g. an sbatch array submission). Skipped on any failure.")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    ENDPOINTS.mkdir(exist_ok=True)

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)

    roles = []
    if args.main_lm:
        roles.append(("main", args.main_lm))
    if args.multilingual_lm:
        roles.append(("multilingual", args.multilingual_lm))
    if args.translate_lm:
        roles.append(("translate", args.translate_lm))
    if not roles:
        raise SystemExit("Nothing to launch: pass at least one of --main_lm/--multilingual_lm/--translate_lm.")  # fmt: skip
    log.info(f"Roles to launch: {', '.join(f'{r}={a}' for r, a in roles)}")

    submitted_ids: list[int] = []
    vllm_jobs: dict[str, dict] = {}

    try:
        for _, alias in roles:
            if MODELS[alias]["provider"] == "vllm" and alias not in vllm_jobs:
                script = MODELS[alias]["launch_script"]
                log.info(f"Submitting {alias} ({script}) with --time={args.job_time}")
                job_id = sbatch(script, args.job_time)
                vllm_jobs[alias] = {"job_id": job_id}
                submitted_ids.append(job_id)
                log.info(f"\tjob_id={job_id}")

        for alias, info in vllm_jobs.items():
            for _ in range(10):
                try:
                    info["log"] = stdout_path(info["job_id"])
                    break
                except (RuntimeError, subprocess.CalledProcessError):
                    time.sleep(2)
            else:
                raise RuntimeError(f"Slurm didn't register job {info['job_id']}")

        for alias, info in vllm_jobs.items():
            log.info(
                f"Waiting for {alias} (job {info['job_id']}) to leave the queue..."
            )
            wait_for_running(info["job_id"], args.queue_timeout)

        for alias, info in vllm_jobs.items():
            log.info(f"Waiting for {alias} (log {info['log']}) to start serving...")
            info["info"] = wait_for_serving(info["log"], args.timeout)
            log.info(f"\tup at http://{info['info']['host']}:{info['info']['port']}/v1")

        azure = None
        for role, alias in roles:
            provider = MODELS[alias]["provider"]
            if provider == "vllm":
                v = vllm_jobs[alias]
                api_base = f"http://{v['info']['host']}:{v['info']['port']}/v1"
                litellm_model = MODELS[alias]["litellm_model"]
                if role == "main":
                    write_main(api_base, "dummy", litellm_model)
                elif role == "multilingual":
                    write_multilingual(api_base, litellm_model)
                elif role == "translate":
                    write_translate(api_base, litellm_model)
            else:  # azure
                if azure is None:
                    azure = get_azure_creds()
                api_base, api_key = azure
                litellm_model = MODELS[alias]["litellm_model"]
                if role == "main":
                    write_main(api_base, api_key, litellm_model)
                elif role == "multilingual":
                    write_multilingual(api_base, litellm_model, api_key)
                else:
                    raise RuntimeError("translategemma cannot be Azure")

        log.info("Healthchecking endpoints...")
        all_healthy = True
        for role, alias in roles:
            provider = MODELS[alias]["provider"]
            litellm_model = MODELS[alias]["litellm_model"]
            served = litellm_model.split("/", 1)[1]
            if provider == "vllm":
                v = vllm_jobs[alias]
                api_base = f"http://{v['info']['host']}:{v['info']['port']}/v1"
                is_ok = healthcheck_vllm(api_base, expected_model=served)
            else:
                api_base = azure[0]
                is_ok = healthcheck_azure(api_base, deployment=served, api_key=azure[1])
            status = "OK" if is_ok else "FAIL"
            all_healthy = all_healthy and is_ok
            log.info(f"\t[{status}] {role:12s} {api_base} (model={served})")

        if not all_healthy:
            raise RuntimeError("one or more endpoints failed healthcheck")

    except (Exception, KeyboardInterrupt) as e:
        log.error(f"{type(e).__name__}: {e}")
        if submitted_ids:
            log.error(f"Cancelling submitted vLLM jobs: {submitted_ids}")
            scancel_all(submitted_ids)
        sys.exit(1)

    log.info("Endpoint files written. Source them with:")
    for role, _ in roles:
        f = {
            "main": "main-lm.env",
            "multilingual": "multilingual-lm.env",
            "translate": "translategemma.env",
        }[role]
        log.info(f"\tsource endpoints/{f}")

    if args.then:
        log.info(f"Firing --then: {args.then}")
        r = subprocess.run(args.then, shell=True, cwd=REPO_ROOT)
        if r.returncode != 0:
            log.error(
                f"--then exited {r.returncode}; vLLM jobs {submitted_ids} are still running "
                f"(scancel them manually if you don't want them)."
            )
            sys.exit(r.returncode)


def sbatch(script: str, job_time: str) -> int:
    out = subprocess.check_output(
        ["sbatch", "--parsable", f"--time={job_time}", script],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    return int(out)


def stdout_path(job_id: int) -> Path:
    out = subprocess.check_output(["scontrol", "show", "job", str(job_id)], text=True)
    m = re.search(r"StdOut=(\S+)", out)
    if not m:
        raise RuntimeError(f"No StdOut for job {job_id}")
    return Path(m.group(1))


_TERMINAL_BAD = {
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "OUT_OF_MEMORY",
    "DEADLINE",
}


def job_state(job_id: int) -> str:
    """Best-effort current Slurm state. squeue while live, sacct once it's gone."""
    r = subprocess.run(
        ["squeue", "-h", "-j", str(job_id), "-o", "%T"],
        capture_output=True,
        text=True,
    )
    s = r.stdout.strip()
    if s:
        return s
    r = subprocess.run(
        ["sacct", "-j", str(job_id), "-n", "-X", "-o", "State"],
        capture_output=True,
        text=True,
    )
    out = r.stdout.strip()
    return out.split()[0] if out else "UNKNOWN"


def wait_for_running(job_id: int, timeout: int) -> None:
    """Block until job leaves PENDING. timeout<0 means wait forever."""
    deadline = time.time() + timeout if timeout >= 0 else None
    last_state = None
    last_log = 0.0
    while True:
        state = job_state(job_id)
        now = time.time()
        if state != last_state or now - last_log > 300:
            log.info(f"\tjob {job_id}: {state}")
            last_state = state
            last_log = now
        if state == "RUNNING":
            return
        if (
            state.startswith("CANCELLED")
            or state in _TERMINAL_BAD
            or state == "COMPLETED"
        ):
            raise RuntimeError(f"job {job_id} entered {state} before running")
        if deadline and time.time() > deadline:
            raise TimeoutError(f"job {job_id} still {state} after {timeout}s")
        time.sleep(20)


def scancel_all(job_ids: list[int]) -> None:
    for jid in job_ids:
        subprocess.run(["scancel", str(jid)], check=False)


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt()


def healthcheck_vllm(
    api_base: str,
    expected_model: str | None = None,
    api_key: str | None = None,
    timeout: int = 180,
) -> bool:
    """Hit <api_base>/models until it returns 200 and (optionally) lists the expected model."""
    url = api_base.rstrip("/") + "/models"
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url)
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    body = json.loads(resp.read().decode())
                    ids = [m.get("id") for m in body.get("data", [])]
                    if expected_model is None or expected_model in ids:
                        return True
                    last_err = f"served {ids}, missing '{expected_model}'"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_err = repr(e)
        time.sleep(2)
    log.warning(f"\thealthcheck FAILED for {url}: {last_err}")
    return False


def healthcheck_azure(
    api_base: str, deployment: str, api_key: str, timeout: int = 30
) -> bool:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": deployment,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }
    ).encode()
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, data=payload, method="POST")
            req.add_header("Authorization", f"Bearer {api_key}")
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    return True
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read()[:200].decode(errors='ignore')}"
            if e.code in (401, 404):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = repr(e)
        time.sleep(2)
    log.warning(f"\thealthcheck FAILED for {url}: {last_err}")
    return False


def wait_for_serving(log_path: Path, timeout: int) -> dict:
    """Poll the log until SERVING, the hsn0 URL, and vLLM's ready marker all appear."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if log_path.exists():
            content = log_path.read_text(errors="ignore")
            m_serv = re.search(
                r"^SERVING \S+ as '(\S+)' on \S+:(\d+)", content, re.MULTILINE
            )
            m_url = re.search(r"http://(\d+\.\d+\.\d+\.\d+):(\d+)/v1", content)
            m_ready = re.search(r"Application startup complete|Uvicorn running on http", content)  # fmt: skip
            if m_serv and m_url and m_ready:
                return {
                    "served_name": m_serv.group(1),
                    "port": int(m_serv.group(2)),
                    "host": m_url.group(1),
                }
        time.sleep(3)
    raise TimeoutError(f"Server didn't become ready in {timeout}s; check {log_path}")


def get_azure_creds() -> tuple[str, str]:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        raise RuntimeError(f".env not found at {env_path}; required for Azure roles")
    load_dotenv(env_path)
    base, key = os.environ.get("OPENAI_API_BASE"), os.environ.get("OPENAI_API_KEY")
    if not (base and key):
        raise RuntimeError("OPENAI_API_BASE and OPENAI_API_KEY must be set in .env")
    return base, key


def write_main(api_base: str, api_key: str, litellm_model: str):
    out = ENDPOINTS / "main-lm.env"
    out.write_text(
        f"export OPENAI_API_BASE={api_base}\n"
        f"export OPENAI_API_KEY={api_key}\n"
        f"export MAIN_LM_MODEL={litellm_model}\n"
    )
    log.info(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


def write_multilingual(api_base: str, litellm_model: str, api_key: str | None = None):
    out = ENDPOINTS / "multilingual-lm.env"
    lines = [
        f"export SMITH_MULTILINGUAL_API_BASE={api_base}",
        f"export SMITH_MULTILINGUAL_MODEL={litellm_model}",
    ]
    if api_key:
        lines.append(f"export OPENAI_API_KEY={api_key}")
    out.write_text("\n".join(lines) + "\n")
    log.info(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


def write_translate(api_base: str, litellm_model: str):
    out = ENDPOINTS / "translategemma.env"
    out.write_text(
        f"export SMITH_TRANSLATION_API_BASE={api_base}\n"
        f"export SMITH_TRANSLATION_MODEL={litellm_model}\n"
    )
    log.info(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


if __name__ == "__main__":
    main()
