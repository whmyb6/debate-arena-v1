"""大模型对话博弈系统 —— 程序入口。

运行方式（必须使用项目自带的虚拟环境）：
    .venv\\Scripts\\python.exe main.py

说明：PySide6 与 Python 3.13 不兼容，因此项目固定使用 Python 3.11 venv。
本入口会做版本自检，若用错解释器会给出明确提示而不是直接崩溃。
"""

from __future__ import annotations

import sys
from pathlib import Path

#: 项目允许的最低/最高 Python 版本
MIN_PY = (3, 9)
#: 已知不兼容的版本（PySide6 安装失败）
KNOWN_BAD = {(3, 13), (3, 14)}


def check_python() -> None:
    """版本自检。"""
    ver = sys.version_info[:2]
    if ver < MIN_PY:
        print(f"[错误] 需要 Python {MIN_PY[0]}.{MIN_PY[1]} 或更高，当前 {ver[0]}.{ver[1]}")
        raise SystemExit(2)
    if ver in KNOWN_BAD:
        print(
            f"[警告] 当前 Python {ver[0]}.{ver[1]} 与 PySide6 不兼容。\n"
            f"       请改用项目虚拟环境运行：\n"
            f"         .venv\\Scripts\\python.exe main.py"
        )
        # 仍尝试继续，若导入失败会给出同样提示


def check_dependency() -> None:
    """依赖自检，给出可操作的修复指引。"""
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print(
            "[错误] 未找到 PySide6。\n"
            "       项目已自带虚拟环境，请用它运行：\n"
            "         .venv\\Scripts\\python.exe main.py\n"
            "       若虚拟环境缺失，重建方式：\n"
            '         "C:\\Users\\Administrator\\AppData\\Local\\Programs\\Python\\Python311\\python.exe" -m venv .venv\n'
            "         .venv\\Scripts\\python.exe -m pip install PySide6"
        )
        raise SystemExit(3)


def main() -> int:
    check_python()
    check_dependency()

    # 保证以脚本所在目录为工作目录，使 config.json / logs 落在项目内
    root = Path(__file__).resolve().parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from gui import run_app

    return run_app(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
