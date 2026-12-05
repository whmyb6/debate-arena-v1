"""为 exe 打包补丁 config.py：冻结模式下 ROOT 指向 exe 所在目录。

开发模式（python main.py）行为完全不变：ROOT = 源码目录。
exe 模式（PyInstaller --onedir）：ROOT = exe 所在可写目录，
使 config.json / secrets.dat / logs 持久化在程序旁，而非临时解压目录。
"""
from pathlib import Path

target = Path("config.py")
src = target.read_text(encoding="utf-8")

old = '''#: 项目根目录
ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
SECRETS_PATH = ROOT / "secrets.dat"
LOG_DIR = ROOT / "logs"'''

new = '''#: 项目根目录
#: 兼容 PyInstaller 冻结模式：exe 下 __file__ 位于临时解压目录，
#: 必须把 ROOT 定向到 exe 所在目录，保证 config/logs 持久化。
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).resolve().parent
else:
    ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
SECRETS_PATH = ROOT / "secrets.dat"
LOG_DIR = ROOT / "logs"'''

if old not in src:
    print("[跳过] 补丁目标未找到（可能已打过）")
else:
    src = src.replace(old, new, 1)
    # 确保 import sys
    if "\nimport sys\n" not in src and "\nimport sys" not in src:
        src = src.replace("import os\n", "import os\nimport sys\n", 1)
    target.write_text(src, encoding="utf-8")
    print("[完成] config.py 已打 exe 补丁")
