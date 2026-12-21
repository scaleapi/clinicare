"""Tests for `openrouter:<model id>` systems: any OpenRouter model on the opencode harness.

What must hold, and why:

  * the system is built from the id at run time: model `openrouter/<id>` (harbor's opencode adapter
    picks its provider from the prefix), credential family `openrouter`, the OpenCodeLocalXDG shim
    every other opencode system uses, and opencode settings keyed to the openrouter provider;
  * the tag names the job dir, so it must be path-safe (OpenRouter ids contain `/` and `:`) and
    unique: a short hash of the full id keeps `a/b:free` and `a/b-free` apart;
  * a malformed id and an `:online` id (server-side web search) are refused before anything runs;
  * OPENROUTER_API_KEY is forwarded and required, and no *_BASE_URL rides along with it;
  * openrouter.ai must be in the build's allowlist: build_tasks.py adds it when the key is set,
    and the preflight refuses a build made without it (the agent would otherwise see only a
    connection error);
  * run_case.py accepts the same names, and its dry run masks the key.

Offline: synthetic task dirs with placeholder ids, no harbor, no Docker, no credentials.

    python scripts/tests/test_openrouter.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "benchmark" / "scripts"))
import build_tasks
import run_case
import run_sweep

TASK = "demo-task-000001"  # placeholder; never a real task id
MODEL = "qwen/qwen3.8-max-0902"

_fails: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  ok    {label}")
    else:
        print(f"  FAIL  {label}" + (f"  ({detail})" if detail else ""))
        _fails.append(label)


def raises(fn, *args) -> str | None:
    """The ValueError message fn raised, or None if it raised nothing."""
    try:
        fn(*args)
    except ValueError as exc:
        return str(exc)
    return None


def digest(model_id: str) -> str:
    """The short hash openrouter_system() appends to a tag."""
    return hashlib.sha256(model_id.encode()).hexdigest()[:8]


def make_tasks(root: Path, hosts: list[str]) -> Path:
    """A built task dir with one placeholder task whose allowlist is `hosts`."""
    task = root / "tasks" / TASK
    task.mkdir(parents=True)
    listed = ", ".join(f'"{h}"' for h in hosts)
    (task / "task.toml").write_text(f"[agent]\nallowed_hosts = [{listed}]\n")
    return root / "tasks"


def preflight(tasks: Path, env: dict[str, str]) -> tuple[int, str]:
    err = io.StringIO()
    with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(err):
        rc = run_sweep.preflight([run_sweep.lookup(f"openrouter:{MODEL}")], str(tasks), "modal")
    return rc, err.getvalue()


def main() -> int:
    print("the system built from an id")
    s = run_sweep.lookup(f"openrouter:{MODEL}")
    check("model is openrouter/<id>", s.model == f"openrouter/{MODEL}", s.model)
    check("credential family is openrouter", s.creds == "openrouter", s.creds)
    check(
        "runs the OpenCodeLocalXDG shim",
        s.agent == ["-a", "clinicare_core.agents.opencode_local_xdg:OpenCodeLocalXDG"],
        str(s.agent),
    )
    cfg = s.web_off[1]
    check(
        "webfetch off and the timeout override on the openrouter provider",
        '"webfetch":false' in cfg and '"openrouter":{"options":{"timeout":false}}' in cfg,
        cfg,
    )
    check(
        "tag is the path-safe id plus a short hash of the full id",
        s.tag == "openrouter-qwen-qwen3.8-max-0902-" + digest(MODEL),
        s.tag,
    )
    variant = run_sweep.lookup("openrouter:meta-llama/llama-4-scout:free").tag
    check(
        "a :variant id gets a path-safe tag",
        variant
        == "openrouter-meta-llama-llama-4-scout-free-" + digest("meta-llama/llama-4-scout:free"),
        variant,
    )
    alias = run_sweep.lookup("openrouter:~moonshotai/kimi-pro-latest")
    check(
        "a ~latest alias is accepted, with a path-safe tag",
        alias.model == "openrouter/~moonshotai/kimi-pro-latest"
        and alias.tag
        == "openrouter--moonshotai-kimi-pro-latest-" + digest("~moonshotai/kimi-pro-latest"),
        f"{alias.model} {alias.tag}",
    )
    # Making an id path-safe maps `/` and `:` to `-`, so these two would share a readable tag.
    a, b = (
        run_sweep.lookup("openrouter:vendor/model:free"),
        run_sweep.lookup("openrouter:vendor/model-free"),
    )
    check(
        "ids that differ only in punctuation get different tags", a.tag != b.tag, f"{a.tag} {b.tag}"
    )
    both = run_sweep.select("openrouter:vendor/model:free,openrouter:vendor/model-free")
    check(
        "select keeps both of them",
        [x.model for x in both] == ["openrouter/vendor/model:free", "openrouter/vendor/model-free"],
        str([x.model for x in both]),
    )
    check("group is openrouter", s.group == "openrouter", s.group)

    print("ids that are refused")
    for bad in (
        "",
        "qwen",
        "/qwen3.8-max",
        "qwen/",
        "qwen/qwen 3.8",
        "qwen/\tx",
        "qwen/x;touch /tmp/pwned",  # harbor puts the model in a shell command unquoted
        "qwen/$(id)",
        "qwen/x`id`",
        "qwen/x|id",
        "qwen/~x",  # `~` only leads an id (OpenRouter's ~latest aliases)
        "~~qwen/x",
    ):
        msg = raises(run_sweep.lookup, f"openrouter:{bad}")
        check(
            f"malformed id {bad!r} -> ValueError",
            msg is not None and "expected an OpenRouter model id" in msg,
            str(msg),
        )
    msg = raises(run_sweep.lookup, f"openrouter:{MODEL}:online")
    check(":online -> ValueError naming web access", msg is not None and "web" in msg, str(msg))

    print("a vendor model on opencode gets a comparability note, once")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        run_sweep.lookup("openrouter:anthropic/claude-opus-5.5")
        run_sweep.lookup("openrouter:anthropic/claude-opus-5.5")
    check("note printed once", err.getvalue().count("not comparable") == 1, err.getvalue())
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        run_sweep.lookup(f"openrouter:{MODEL}")
    check("no note for a model without its own CLI", err.getvalue() == "", err.getvalue())

    print("lookup and select")
    check(
        "a listed tag still resolves",
        run_sweep.lookup("codex-gpt56sol").model == "openai/gpt-5.6-sol",
    )
    check("an unknown tag -> None", run_sweep.lookup("no-such-system") is None)
    chosen = [x.tag for x in run_sweep.select(f"openrouter:{MODEL},codex-gpt56sol")]
    check(
        "select mixes listed and openrouter tags", chosen == ["codex-gpt56sol", s.tag], str(chosen)
    )
    chosen = [x.tag for x in run_sweep.select(f"openrouter:{MODEL},openrouter:{MODEL}")]
    check("a repeated openrouter model is selected once", chosen == [s.tag], str(chosen))
    check(
        "`all` lists no openrouter system",
        all(x.creds != "openrouter" for x in run_sweep.select("all")),
    )
    check("select refuses a malformed id", raises(run_sweep.select, "openrouter:qwen") is not None)

    print("credentials")
    with mock.patch.dict(
        os.environ,
        {"OPENROUTER_API_KEY": "k", "OPENAI_BASE_URL": "https://gw.example/v1"},
        clear=True,
    ):
        got = run_sweep.creds("openrouter")
    check(
        "forwards OPENROUTER_API_KEY and no base URL",
        got == ["--ae", "OPENROUTER_API_KEY=k"],
        str(got),
    )
    with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
        got = run_sweep.creds("openrouter", dry_run=True)
    check(
        "dry run without the key -> placeholder",
        got == ["--ae", "OPENROUTER_API_KEY=<unset:OPENROUTER_API_KEY>"],
        str(got),
    )

    print("the harbor command")
    with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}, clear=True):
        cmd = run_sweep.build_cmd(s, "benchmark/tasks", k=1, n=1, backend="docker")
    check("-m openrouter/<id>", cmd[cmd.index("-m") + 1] == f"openrouter/{MODEL}")
    check("job name from the tag", cmd[cmd.index("--job-name") + 1] == f"cbench_sweep_{s.tag}")
    check("opencode settings passed", cfg in cmd)

    print("allowlist: build_tasks")
    with (
        mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}, clear=True),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        hosts = build_tasks.allowed_hosts()
    check("key set -> openrouter.ai allowlisted", "openrouter.ai" in hosts, str(hosts))
    with mock.patch.dict(os.environ, {}, clear=True):
        hosts = build_tasks.allowed_hosts()
    check("key unset -> openrouter.ai not allowlisted", "openrouter.ai" not in hosts, str(hosts))
    with (
        mock.patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "k", "CLINICARE_ALLOWED_HOSTS": "api.openai.com"},
            clear=True,
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        hosts = build_tasks.allowed_hosts()
    check("added on top of CLINICARE_ALLOWED_HOSTS too", "openrouter.ai" in hosts, str(hosts))
    check(
        "build_tasks.KEY_HOSTS matches run_sweep.FIXED_HOST",
        build_tasks.KEY_HOSTS
        == {run_sweep.API_KEY_VAR[f]: h for f, h in run_sweep.FIXED_HOST.items()},
    )

    print("allowlist: preflight")
    env = {"MIMIC_API_SECRET": "s", "OPENROUTER_API_KEY": "k"}
    with tempfile.TemporaryDirectory() as tmp:
        tasks = make_tasks(Path(tmp), ["api.openai.com", "mimic-tools.internal"])
        rc, err = preflight(tasks, env)
        check("build without openrouter.ai -> refused", rc == 1, err)
        check(
            "refusal says to rebuild with the key set",
            "OPENROUTER_API_KEY" in err and "openrouter.ai" in err,
            err,
        )
    with tempfile.TemporaryDirectory() as tmp:
        tasks = make_tasks(Path(tmp), ["openrouter.ai", "mimic-tools.internal"])
        rc, err = preflight(tasks, env)
        check("build with openrouter.ai -> go", rc == 0, err)
        rc, err = preflight(tasks, {"MIMIC_API_SECRET": "s"})
        check("no OPENROUTER_API_KEY -> refused", rc == 1 and "OPENROUTER_API_KEY" in err, err)

    print("run_case.py")
    with tempfile.TemporaryDirectory() as tmp:
        tasks = make_tasks(Path(tmp), ["openrouter.ai"])
        argv = [
            "run_case.py",
            "--system",
            f"openrouter:{MODEL}",
            "--task-id",
            TASK,
            "--jobs-dir",
            tmp,
            "--job-name",
            "j",
            "--tasks",
            str(tasks),
            "--dry-run",
        ]
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(run_case, "load_env", return_value={}),
            mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-secret"}, clear=True),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = run_case.main()
        check("dry run exits 0", rc == 0, err.getvalue())
        check(
            "dry run runs openrouter/<id>",
            f"-m openrouter/{MODEL}" in out.getvalue(),
            out.getvalue(),
        )
        check(
            "dry run masks the key",
            "sk-secret" not in out.getvalue() and "OPENROUTER_API_KEY=***" in out.getvalue(),
            out.getvalue(),
        )
        argv[2] = "openrouter:qwen"
        err = io.StringIO()
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(run_case, "load_env", return_value={}),
            contextlib.redirect_stderr(err),
        ):
            rc = run_case.main()
        check("malformed id -> exit 2", rc == run_case.EXIT_USAGE, err.getvalue())

    print()
    if _fails:
        print(f"{len(_fails)} FAILURE(S): " + "; ".join(_fails))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
