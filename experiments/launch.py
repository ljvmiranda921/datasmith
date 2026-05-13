"""Orchestrate Slurm-launched vLLM endpoints + Azure overrides for SMITH."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
ENDPOINTS = REPO_ROOT / "endpoints"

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
    parser.add_argument("--main_lm", choices=["qwen", "gemma3", "kimi"], required=True)
    parser.add_argument("--multilingual_lm", choices=["qwen", "gemma3", "kimi"], required=True)
    parser.add_argument("--timeout", type=int, default=900, help="Seconds to wait for each vLLM server to come up.")
    parser.add_argument("--job_time", default="4:00:00", help="Slurm --time for each sbatch job (overrides the #SBATCH --time in the script).")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    ENDPOINTS.mkdir(exist_ok=True)

    roles = [
        ("main", args.main_lm),
        ("multilingual", args.multilingual_lm),
        ("translate", "translategemma"),
    ]

    vllm_jobs: dict[str, dict] = {}
    for _, alias in roles:
        if MODELS[alias]["provider"] == "vllm" and alias not in vllm_jobs:
            script = MODELS[alias]["launch_script"]
            print(f"Submitting {alias} ({script}) with --time={args.job_time}")
            job_id = sbatch(script, args.job_time)
            vllm_jobs[alias] = {"job_id": job_id}
            print(f"\tjob_id={job_id}")

    for alias, info in vllm_jobs.items():
        for _ in range(10):
            try:
                info["log"] = stdout_path(info["job_id"])
                break
            except (RuntimeError, subprocess.CalledProcessError):
                time.sleep(2)
        else:
            sys.exit(f"Slurm didn't register job {info['job_id']}")

    for alias, info in vllm_jobs.items():
        print(f"Waiting for {alias} (log {info['log']})...")
        info["info"] = wait_for_serving(info["log"], args.timeout)
        print(f"\tup at http://{info['info']['host']}:{info['info']['port']}/v1")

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
                sys.exit("translategemma cannot be Azure")

    print("\nHealthchecking endpoints...")
    all_healthy = True
    for role, alias in roles:
        provider = MODELS[alias]["provider"]
        litellm_model = MODELS[alias]["litellm_model"]
        served = litellm_model.split("/", 1)[1]
        if provider == "vllm":
            v = vllm_jobs[alias]
            api_base = f"http://{v['info']['host']}:{v['info']['port']}/v1"
            ok = healthcheck_vllm(api_base, expected_model=served)
        else:
            api_base = azure[0]
            ok = healthcheck_azure(api_base, deployment=served, api_key=azure[1])
        status = "OK" if ok else "FAIL"
        all_healthy = all_healthy and ok
        print(f"\t[{status}] {role:12s} {api_base} (model={served})")

    print("\nEndpoint files written. Source them with:")
    for role, _ in roles:
        f = {
            "main": "main-lm.env",
            "multilingual": "multilingual-lm.env",
            "translate": "translategemma.env",
        }[role]
        print(f"\tsource endpoints/{f}")

    if not all_healthy:
        sys.exit(1)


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
    print(f"\thealthcheck FAILED for {url}: {last_err}")
    return False


def healthcheck_azure(
    api_base: str, deployment: str, api_key: str, timeout: int = 30
) -> bool:
    """1-token chat completion against the named deployment — verifies host, auth, and name."""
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
    print(f"\thealthcheck FAILED for {url}: {last_err}")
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
        sys.exit(f".env not found at {env_path}; required for Azure roles")
    load_dotenv(env_path)
    base, key = os.environ.get("OPENAI_API_BASE"), os.environ.get("OPENAI_API_KEY")
    if not (base and key):
        sys.exit("OPENAI_API_BASE and OPENAI_API_KEY must be set in .env")
    return base, key


def write_main(api_base: str, api_key: str, litellm_model: str):
    out = ENDPOINTS / "main-lm.env"
    out.write_text(
        f"export OPENAI_API_BASE={api_base}\n"
        f"export OPENAI_API_KEY={api_key}\n"
        f"export MAIN_LM_MODEL={litellm_model}\n"
    )
    print(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


def write_multilingual(api_base: str, litellm_model: str, api_key: str | None = None):
    out = ENDPOINTS / "multilingual-lm.env"
    lines = [
        f"export SMITH_MULTILINGUAL_API_BASE={api_base}",
        f"export SMITH_MULTILINGUAL_MODEL={litellm_model}",
    ]
    if api_key:
        lines.append(f"export OPENAI_API_KEY={api_key}")
    out.write_text("\n".join(lines) + "\n")
    print(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


def write_translate(api_base: str, litellm_model: str):
    out = ENDPOINTS / "translategemma.env"
    out.write_text(
        f"export SMITH_TRANSLATION_API_BASE={api_base}\n"
        f"export SMITH_TRANSLATION_MODEL={litellm_model}\n"
    )
    print(f"\t-> {out.relative_to(REPO_ROOT)} (model={litellm_model})")


if __name__ == "__main__":
    main()
