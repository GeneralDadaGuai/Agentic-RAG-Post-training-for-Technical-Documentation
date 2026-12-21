"""Load separate teacher/search settings, then replace this process with the launcher.

Credential files are literal text, never shell code. Existing nonempty process
settings take precedence. Teacher and Search keys never substitute for each other.
"""
from __future__ import annotations

import getpass
import os
from pathlib import Path
import sys
import tempfile
import warnings

TEACHER_VARIABLES = frozenset({"TEACHER_API_KEY", "TEACHER_BASE_URL", "TEACHER_MODEL"})


def load_teacher_environment(root, environ):
    """Return a copy with missing/empty teacher variables filled from root/.env."""
    return _load_literal_environment(Path(root) / ".env", environ, TEACHER_VARIABLES)


def load_search_environment(root, environ):
    """Fill only DEEPSEEK_API_KEY from the separate root/.env.search file."""
    return _load_literal_environment(Path(root) / ".env.search", environ, {"DEEPSEEK_API_KEY"})


def _load_literal_environment(path, environ, allowed):
    result = dict(environ)
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or key not in allowed or result.get(key, "").strip():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        result[key] = value
    return result


def save_search_key(root, key):
    """Atomically save one literal credential; the temporary file starts at 0600."""
    if not key.strip() or any(character in key for character in "\r\n\x00"):
        raise ValueError("Empty or multiline credential")
    key = key.strip()
    if any(character.isspace() for character in key) or any(c in key for c in "\"'"):
        raise ValueError("Paste the key only, without quotes or whitespace")
    path = Path(root) / ".env.search"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".env.search.", delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            stream.write("DEEPSEEK_API_KEY=" + key + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def configure_search(root):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("粘贴 DeepSeek Search Key（输入隐藏，回车保存）: ")
        save_search_key(root, key)
    except (EOFError, KeyboardInterrupt):
        print("已取消，未修改 Search 配置。", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Search 配置未保存: {type(exc).__name__}；请在交互终端只粘贴 Key，不加引号或换行。",
              file=sys.stderr)
        return 1
    print("Search Key 已保存到项目 .env.search（权限 600）；教师配置未修改，未发送 API 请求。")
    print("新 SSH 终端启动 SFT 采集时会自动读取；当前终端已 export 的非空值仍优先。")
    return 0


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments == ["--configure-search"]:
        return configure_search(root)
    try:
        environment = load_teacher_environment(root, os.environ)
    except Exception as exc:
        print(f"Teacher environment load failed: {type(exc).__name__} (.env)", file=sys.stderr)
        return 1
    try:
        environment = load_search_environment(root, environment)
    except Exception as exc:
        print(f"Search environment load failed: {type(exc).__name__} (.env.search)", file=sys.stderr)
        return 1
    environment["ADAPTIVE_TEACHER_ENV_LOADED"] = "1"
    launcher = root / "scripts" / "run_adaptive_sft_pilot.sh"
    try:
        os.execvpe("bash", ["bash", str(launcher), *arguments], environment)
    except Exception as exc:
        print(f"Launcher execution failed: {type(exc).__name__} ({launcher.name})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
