# -*- coding: utf-8 -*-
"""一键创建"大模型博弈系统"桌面快捷方式（双击运行本文件即可）。
无界面（.pyw），完成后弹提示框。"""
import os
import tkinter as tk
from tkinter import messagebox


def main():
    exe = r"D:\workbuddy开发项目\大模型博弈系统\dist_v130\大模型博弈系统\大模型博弈系统.exe"
    if not os.path.exists(exe):
        return False, f"未找到 exe：\n{exe}"
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return False, "缺少 pywin32，请先安装：\npip install pywin32"

    pythoncom.CoInitialize()
    ws = win32com.client.Dispatch("WScript.Shell")
    desktop = ws.SpecialFolders("Desktop")
    lnk_path = os.path.join(desktop, "大模型博弈系统.lnk")
    sc = ws.CreateShortcut(lnk_path)
    sc.TargetPath = exe
    sc.WorkingDirectory = os.path.dirname(exe)
    sc.Description = "大模型对话博弈系统（Dual-LLM Debate Arena）"
    sc.IconLocation = f"{exe},0"
    sc.Save()
    return True, f"快捷方式已创建：\n{lnk_path}\n\n目标：{exe}"


if __name__ == "__main__":
    ok, msg = main()
    root = tk.Tk()
    root.withdraw()
    if ok:
        messagebox.showinfo("创建成功", msg)
    else:
        messagebox.showerror("创建失败", msg)
    root.destroy()
