"""配置读写：GUI 配置的持久化。

安全约定：
1. 落盘到 config.json 的 api_key 一律脱敏，绝不写明文；
2. 需要在进程间传递真实密钥时，使用 Windows DPAPI 加密的 secrets.dat；
3. 任何情况下日志目录都不出现明文密钥。
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

from models import SessionConfig, SpeakerConfig, mask_secret

#: 项目根目录
#: 兼容 PyInstaller 冻结模式：exe 下 __file__ 位于临时解压目录，
#: 必须把 ROOT 定向到 exe 所在目录，保证 config/logs 持久化。
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
SECRETS_PATH = ROOT / "secrets.dat"
LOG_DIR = ROOT / "logs"


# --------------------------------------------------------------------------
# DPAPI（Windows 数据保护 API）——用于本机保存真实密钥
# --------------------------------------------------------------------------

def _dpapi_available() -> bool:
    return os.name == "nt"


def _dpapi_protect(plain: str) -> bytes | None:
    """用当前用户身份加密。失败返回 None。"""
    if not _dpapi_available():
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32

        raw = plain.encode("utf-8")
        blob_in = DATA_BLOB(len(raw), ctypes.cast(
            ctypes.create_string_buffer(raw, len(raw)), ctypes.POINTER(ctypes.c_char)))
        blob_out = DATA_BLOB()

        if not crypt32.CryptProtectData(
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
        ):
            return None

        try:
            buf = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            kernel32.LocalFree(blob_out.pbData)
        return buf
    except Exception:
        return None


def _dpapi_unprotect(cipher: bytes) -> str | None:
    if not _dpapi_available():
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt

        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", wt.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

        crypt32 = ctypes.windll.crypt32
        kernel32 = ctypes.windll.kernel32

        blob_in = DATA_BLOB(len(cipher), ctypes.cast(
            ctypes.create_string_buffer(cipher, len(cipher)), ctypes.POINTER(ctypes.c_char)))
        blob_out = DATA_BLOB()

        if not crypt32.CryptUnprotectData(
            ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
        ):
            return None
        try:
            buf = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            kernel32.LocalFree(blob_out.pbData)
        return buf.decode("utf-8")
    except Exception:
        return None


def _fallback_obfuscate(plain: str) -> bytes:
    """非 Windows 或无 DPAPI 时的退化方案：仅做可逆混淆，并明确标记。

    这不是加密，只用于避免明文直接可读。日志中不会用到它。
    """
    return b"OBF1:" + base64.b64encode(plain.encode("utf-8"))


def _fallback_deobfuscate(data: bytes) -> str | None:
    if data.startswith(b"OBF1:"):
        try:
            return base64.b64decode(data[5:]).decode("utf-8")
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------
# 密钥存取
# --------------------------------------------------------------------------

def save_secrets(config: SessionConfig) -> bool:
    """保存双方真实密钥到本机加密文件。成功返回 True。

    注意：这里保存的是**真实密钥**，但文件是 DPAPI 加密的；
    同时写出的 config.json 里密钥是脱敏的。
    """
    payload = {
        "a": config.speaker_a.api_key or "",
        "b": config.speaker_b.api_key or "",
    }
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    blob = _dpapi_protect(raw.decode("utf-8"))
    if blob is None:
        blob = _fallback_obfuscate(raw.decode("utf-8"))
    try:
        SECRETS_PATH.write_bytes(blob)
        return True
    except OSError:
        return False


def load_secrets() -> dict[str, str]:
    """读取双方真实密钥。失败返回空字典。"""
    if not SECRETS_PATH.exists():
        return {}
    try:
        blob = SECRETS_PATH.read_bytes()
    except OSError:
        return {}
    plain = _dpapi_unprotect(blob)
    if plain is None:
        plain = _fallback_deobfuscate(blob)
    if not plain:
        return {}
    try:
        data = json.loads(plain)
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {"a": str(data.get("a", "")), "b": str(data.get("b", ""))}


# --------------------------------------------------------------------------
# 配置读写
# --------------------------------------------------------------------------

def save_config(config: SessionConfig, *, include_secrets: bool = True) -> bool:
    """保存配置。config.json 中密钥始终脱敏。"""
    try:
        data = config.to_dict(mask=True)
        CONFIG_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        return False
    if include_secrets:
        save_secrets(config)
    return True


def load_config() -> SessionConfig:
    """加载配置，并把本机保存的真实密钥填回。

    文件不存在或损坏时返回默认配置（不抛异常，保证 GUI 一定起得来）。
    """
    config = SessionConfig()
    if CONFIG_PATH.exists():
        try:
            raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            config = SessionConfig.from_dict(raw)
        except (OSError, json.JSONDecodeError):
            config = SessionConfig()

    secrets = load_secrets()
    if secrets.get("a"):
        config.speaker_a.api_key = secrets["a"]
    if secrets.get("b"):
        config.speaker_b.api_key = secrets["b"]
    return config


def verify_no_plaintext_secret() -> tuple[bool, list[str]]:
    """自检：确认 config.json 中不含明文密钥。

    返回 (是否通过, 问题列表)。用于测试与启动自检。
    """
    problems: list[str] = []
    if not CONFIG_PATH.exists():
        return True, problems
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"config.json 无法解析: {exc}"]

    for key in ("speaker_a", "speaker_b"):
        sub = data.get(key) or {}
        value = str(sub.get("api_key", ""))
        if value and "***" not in value:
            problems.append(f"{key}.api_key 疑似明文（未脱敏）")
    return (not problems), problems


__all__ = [
    "ROOT",
    "CONFIG_PATH",
    "SECRETS_PATH",
    "LOG_DIR",
    "save_config",
    "load_config",
    "save_secrets",
    "load_secrets",
    "mask_secret",
    "verify_no_plaintext_secret",
]
