"""Controller 交互命令行：只负责命令解析、表格展示和跨线程调用。"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import shlex
import sys
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

from common.bundles import (
    DECODE_ALGORITHMS,
    GATEWAY_ALGORITHM_BUNDLES,
    PREFILL_ALGORITHMS,
)


def _bundle_help() -> str:
    return "\n".join(
        f"      {name:<14} prefill={mapping['prefill']}, decode={mapping['decode']}"
        for name, mapping in GATEWAY_ALGORITHM_BUNDLES.items()
    )


HELP_TEXT = f"""Controller 命令
  help / ?                                      显示本帮助
  history                                       显示本次会话的命令历史
  clear / cls                                   清屏
  quit / exit                                   优雅停止 Controller

  show scheduler                                当前一级调度器、热切换范围与生效配置
  show pools [--precision N]                    池状态表（N=0~6，默认 2 位小数）
  show gateway [-t <prefill|decode|both>]       二级网关调度器状态（省略或 both 为全部）

  switch scheduler -m <name>                    热切换/重载一级调度器，并重新读取 YAML
  switch scheduler <name>                       同上（位置参数形式）
  switch gateway -t <prefill|decode|both> -a <algorithm> [-p <pool_id>]
                                                切换二级调度算法；-t both 时 -a 取组合策略
  switch gateway -b <bundle> [-p <pool_id>]     一次性同时切换 prefill + decode
  switch gateway <type> <algorithm> [-p <id>]   同上（位置参数形式）

可用组合策略（-t both / -b）:
{_bundle_help()}

二级算法:
  prefill: {", ".join(PREFILL_ALGORITHMS)}
  decode : {", ".join(DECODE_ALGORITHMS)}

提示: 一级调度器的可选算法见 `show scheduler` 输出。
交互: ↑/↓ 浏览历史命令，Tab 补全命令/算法，Ctrl+C 退出。
"""


class CommandError(ValueError):
    """命令格式或参数错误。"""


@dataclass(frozen=True)
class Command:
    action: str
    name: Optional[str] = None
    precision: int = 2
    target: Optional[str] = None      # gateway 命令作用的池类型：prefill / decode / both
    pool_id: Optional[int] = None     # gateway 命令可选：只作用于单个 pool_id


def parse_command(text: str) -> Command:
    try:
        parts = shlex.split(text.strip())
    except ValueError as exc:
        raise CommandError(f"命令解析失败: {exc}") from exc

    if not parts:
        return Command("noop")
    if parts in (["quit"], ["exit"]):
        return Command("quit")
    if len(parts) == 1 and parts[0] in ("help", "?"):
        return Command("help")
    if parts == ["history"]:
        return Command("history")
    if len(parts) == 1 and parts[0] in ("clear", "cls"):
        return Command("clear")
    if parts == ["show", "scheduler"]:
        return Command("show_scheduler")
    if len(parts) >= 2 and parts[:2] == ["show", "pools"]:
        precision = 2
        if len(parts) == 4 and parts[2] == "--precision":
            try:
                precision = int(parts[3])
            except ValueError as exc:
                raise CommandError("precision 必须是 0~6 的整数") from exc
        elif len(parts) != 2:
            raise CommandError("用法: show pools [--precision N]")
        if not 0 <= precision <= 6:
            raise CommandError("precision 必须在 0~6 之间")
        return Command("show_pools", precision=precision)
    if len(parts) == 4 and parts[:3] == ["switch", "scheduler", "-m"]:
        if not parts[3]:
            raise CommandError("缺少调度器名称")
        return Command("switch_scheduler", name=parts[3])
    if (len(parts) == 3 and parts[:2] == ["switch", "scheduler"]
            and not parts[2].startswith("-")):
        return Command("switch_scheduler", name=parts[2])
    if parts[:2] == ["switch", "scheduler"]:
        raise CommandError("用法: switch scheduler -m <name>")

    # ---------- show gateway [-t <prefill|decode|both>] ----------
    if len(parts) >= 2 and parts[0] == "show" and parts[1] == "gateway":
        rest = parts[2:]

        def _show_target(value: str) -> Optional[str]:
            if value == "both":
                return None
            if value in ("prefill", "decode"):
                return value
            raise CommandError("用法: show gateway [-t <prefill|decode|both>]")

        if not rest:
            return Command("show_gateway")
        if len(rest) == 1:
            return Command("show_gateway", target=_show_target(rest[0]))
        if len(rest) == 2 and rest[0] == "-t":
            return Command("show_gateway", target=_show_target(rest[1]))
        raise CommandError("用法: show gateway [-t <prefill|decode|both>]")

    # ---------- switch gateway ... ----------
    if len(parts) >= 2 and parts[0] == "switch" and parts[1] == "gateway":
        rest = parts[2:]
        target = None
        algo = None
        pool_id = None
        used_bundle = False
        positional = []
        i = 0
        while i < len(rest):
            p = rest[i]
            if p == "-t" and i + 1 < len(rest):
                target = rest[i + 1]
                i += 2
                continue
            if p == "-a" and i + 1 < len(rest):
                if used_bundle:
                    raise CommandError("不能同时使用 -b 与 -a")
                algo = rest[i + 1]
                i += 2
                continue
            if p == "-b" and i + 1 < len(rest):
                if used_bundle or algo is not None:
                    raise CommandError("不能同时使用 -b 与 -a")
                used_bundle = True
                target = "both"
                algo = rest[i + 1]
                i += 2
                continue
            if p == "-p" and i + 1 < len(rest):
                try:
                    pool_id = int(rest[i + 1])
                except ValueError as exc:
                    raise CommandError("-p 必须是整数 pool_id") from exc
                i += 2
                continue
            if not p.startswith("-"):
                positional.append(p)
                i += 1
                continue
            raise CommandError(f"未知参数: {p}")
        if target is None and positional:
            target = positional.pop(0)
        if algo is None and positional:
            algo = positional.pop(0)
        if positional:
            raise CommandError("参数过多: switch gateway <type> <algorithm> [-p <pool_id>]")
        if target not in ("prefill", "decode", "both"):
            raise CommandError(
                "用法: switch gateway -t <prefill|decode|both> -a <algorithm|bundle> "
                "[-p <pool_id>]"
            )
        if not algo:
            raise CommandError("缺少算法/组合策略名称")
        return Command("switch_gateway", target=target, name=algo, pool_id=pool_id)

    raise CommandError(f"未知命令: {text.strip()}")


def format_scheduler_status(status: dict) -> str:
    lines = [
        f"Current scheduler : {status.get('name', '-')}",
        f"Hot switch        : {'enabled' if status.get('hot_switch_enabled') else 'disabled'}",
        "Available         : " + ", ".join(status.get("hot_switch_algorithms", [])),
        "Applied config:",
    ]
    config = status.get("applied_config") or {}
    if not config:
        lines.append("  (none)")
    else:
        for key in sorted(config):
            lines.append(f"  {key} = {config[key]}")
    return "\n".join(lines)


def _float_text(value, precision: int) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return str(value)


def _short_text(value, width: int = 28) -> str:
    text = str(value or "-")
    return text if len(text) <= width else text[:width - 3] + "..."


def format_pool_table(snapshot: dict, precision: int = 2) -> str:
    """将 ControllerService 的池快照格式化为 ASCII 表格。"""
    pools = list(snapshot.get("pools", []))
    if not pools:
        return "No pools registered."

    type_order = {"prefill": 0, "decode": 1}
    pools.sort(key=lambda p: (
        type_order.get(str(getattr(p.get("pool_type"), "value", p.get("pool_type"))), 9),
        p.get("pool_id", 0),
    ))
    now = float(snapshot.get("now", 0.0))
    timeout = float(snapshot.get("heartbeat_timeout", 0.0))
    headers = [
        "ID", "Type", "Address", "Inst", "Compute", "NIC", "NIC BW(Mbps)",
        "GPU Util(%)", "GPU Mem(%)", "Model", "Status", "Age(s)",
    ]
    numeric = {"ID", "Inst", "Compute", "NIC", "NIC BW(Mbps)",
               "GPU Util(%)", "GPU Mem(%)", "Age(s)"}
    rows = []
    for pool in pools:
        pool_type = getattr(pool.get("pool_type"), "value", pool.get("pool_type"))
        age = max(0.0, now - float(pool.get("last_heartbeat", now)))
        status = "alive" if age <= timeout else "dead"
        rows.append([
            str(pool.get("pool_id", "-")),
            str(pool_type or "-"),
            f"{pool.get('ip', '-')}:{pool.get('port', '-')}",
            str(pool.get("instance_count", "-")),
            _float_text(pool.get("compute_load"), precision),
            _float_text(pool.get("nic_load"), precision),
            _float_text(pool.get("nic_bandwidth"), precision),
            _float_text(pool.get("gpu_util"), precision),
            _float_text(pool.get("gpu_mem_usage"), precision),
            _short_text(pool.get("model_name")),
            status,
            _float_text(age, precision),
        ])

    widths = [len(header) for header in headers]
    for row in rows:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def render(row):
        cells = []
        for header, width, value in zip(headers, widths, row):
            cells.append(value.rjust(width) if header in numeric else value.ljust(width))
        return "| " + " | ".join(cells) + " |"

    return "\n".join([border, render(headers), border]
                     + [render(row) for row in rows] + [border])


def format_gateway_snapshot(snapshot: dict) -> str:
    """将网关调度器状态/切换结果格式化为 ASCII 表格。"""
    results = list(snapshot.get("results", []))
    if not results:
        return "No gateways matched."
    headers = ["PoolID", "Type", "Address", "OK", "Info"]
    default_type = snapshot.get("pool_type") or "-"
    rows = []
    for r in results:
        address = f"{r.get('ip', '-')}:{r.get('port', '-')}"
        ok = "ok" if r.get("ok") else "FAIL"
        info = r.get("algorithm") or r.get("detail") or r.get("status") or ""
        if isinstance(info, (dict, list)):
            info = json.dumps(info, ensure_ascii=False)
        rows.append([
            str(r.get("pool_id", "-")),
            str(r.get("pool_type") or default_type),
            address,
            ok,
            _short_text(str(info), 60),
        ])
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, val in enumerate(row):
            widths[idx] = max(widths[idx], len(val))
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def render(row):
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(row)) + " |"

    return "\n".join([border, render(headers), border]
                     + [render(row) for row in rows] + [border])


def _load_readline():
    """优先 GNU readline；Windows 下退而尝试 pyreadline3 / pyreadline。"""
    try:
        import readline  # noqa: F401
        return readline
    except Exception:
        pass
    for module_name in ("pyreadline3", "pyreadline"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        factory = getattr(module, "Readline", None)
        try:
            return factory() if callable(factory) else module
        except Exception:
            continue
    return None


def _completion_words():
    words = [
        "help", "?", "history", "clear", "cls", "quit", "exit",
        "show", "switch", "scheduler", "pools", "gateway",
        "prefill", "decode", "both",
        "-t", "-a", "-b", "-p", "-m", "--precision",
    ]
    words.extend(GATEWAY_ALGORITHM_BUNDLES)
    words.extend(PREFILL_ALGORITHMS)
    words.extend(DECODE_ALGORITHMS)
    try:
        from controller.SchedulerService import HOT_SWITCH_ALGORITHMS
        words.extend(HOT_SWITCH_ALGORITHMS)
    except Exception:
        pass
    return tuple(dict.fromkeys(words))


def _complete_token(text, words):
    head, sep, token = text.rpartition(" ")
    if not token:
        return None
    matches = [word for word in words if word.startswith(token)]
    if len(matches) == 1:
        return head + sep + matches[0] + " "
    if matches:
        common = os.path.commonprefix(matches)
        if len(common) > len(token):
            return head + sep + common
    return None


def _windows_read_line(prompt, history, words):
    """无 readline 时的 Windows 控制台行编辑器：↑/↓ 历史、Tab 补全。"""
    import msvcrt

    buffer = []
    history_index = len(history)
    shown = 0

    def redraw():
        nonlocal shown
        text = "".join(buffer)
        sys.stdout.write("\r" + prompt + text + " " * max(0, shown - len(text)))
        sys.stdout.write("\r" + prompt + text)
        sys.stdout.flush()
        shown = len(text)

    sys.stdout.write(prompt)
    sys.stdout.flush()
    while True:
        char = msvcrt.getwch()
        if char in ("\r", "\n"):
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(buffer)
        if char == "\x03":
            raise KeyboardInterrupt
        if char == "\x04":
            if not buffer:
                raise EOFError
            continue
        if char == "\x08":
            if buffer:
                buffer.pop()
                redraw()
            continue
        if char in ("\x00", "\xe0"):
            key = msvcrt.getwch()
            if key == "H" and history_index > 0:
                history_index -= 1
                buffer = list(history[history_index])
                redraw()
            elif key == "P":
                if history_index < len(history) - 1:
                    history_index += 1
                    buffer = list(history[history_index])
                else:
                    history_index = len(history)
                    buffer = []
                redraw()
            continue
        if char == "\t":
            completed = _complete_token("".join(buffer), words)
            if completed is not None:
                buffer = list(completed)
                redraw()
            continue
        if char >= " ":
            buffer.append(char)
            sys.stdout.write(char)
            sys.stdout.flush()
            shown += 1


def _setup_input(history):
    """返回可用的行读取函数；优先 readline，否则 Windows 控制台编辑。"""
    words = _completion_words()
    readline_module = _load_readline()
    if readline_module is not None:
        try:
            def completer(text, state):
                matches = [word for word in words if word.startswith(text)]
                return matches[state] if state < len(matches) else None

            readline_module.set_completer(completer)
            readline_module.set_completer_delims(" \t")
            readline_module.parse_and_bind("tab: complete")
            return lambda prompt: input(prompt)
        except Exception:
            pass
    if sys.platform == "win32" and sys.stdin.isatty():
        return lambda prompt: _windows_read_line(prompt, history, words)
    return lambda prompt: input(prompt)


def run_controller_cli(
    app,
    server,
    ready_event,
    stop_event,
    switch_callback: Callable[[str], Awaitable[dict]],
    status_callback: Callable[[], Awaitable[dict]],
    pools_callback: Callable[[], Awaitable[dict]],
    gateway_switch_callback: Optional[Callable[..., Awaitable[dict]]] = None,
    gateway_status_callback: Optional[Callable[..., Awaitable[dict]]] = None,
) -> None:
    """在独立线程运行；业务协程始终提交到 uvicorn 所在事件循环。"""
    while not stop_event.is_set():
        if ready_event.wait(0.1):
            break
    if stop_event.is_set() or not ready_event.is_set():
        return

    loop = app.state.controller_loop

    def submit(coro):
        return asyncio.run_coroutine_threadsafe(coro, loop).result()

    history = []
    read_line = _setup_input(history)

    print("=" * 72)
    print("[CLI] Controller CLI ready. Input 'help' for commands.")
    print("=" * 72)
    while not stop_event.is_set():
        try:
            text = read_line("controller-cli> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            text = "quit"
        if text and text != "quit":
            history.append(text)

        try:
            command = parse_command(text)
            if command.action == "noop":
                continue
            if command.action == "help":
                print(HELP_TEXT)
            elif command.action == "history":
                if history:
                    for index, item in enumerate(history, 1):
                        print(f"{index:>3}  {item}")
                else:
                    print("[CLI] 暂无历史命令")
            elif command.action == "clear":
                os.system("cls" if os.name == "nt" else "clear")
            elif command.action == "show_scheduler":
                print(format_scheduler_status(submit(status_callback())))
            elif command.action == "show_pools":
                snapshot = submit(pools_callback())
                print(format_pool_table(snapshot, command.precision))
            elif command.action == "switch_scheduler":
                print(f"[CLI] Switching to {command.name} and reloading its config ...")
                status = submit(switch_callback(command.name))
                print(f"[CLI] Switch succeeded.\n{format_scheduler_status(status)}")
            elif command.action == "show_gateway":
                if gateway_status_callback is None:
                    print("[CLI] 网关状态查询未启用")
                else:
                    snap = submit(gateway_status_callback(command.target))
                    print(format_gateway_snapshot(snap))
            elif command.action == "switch_gateway":
                if gateway_switch_callback is None:
                    print("[CLI] 网关二级调度切换未启用")
                else:
                    mapping = GATEWAY_ALGORITHM_BUNDLES.get(command.name)
                    if command.target == "both" and mapping:
                        print(
                            f"[CLI] Bundle '{command.name}': "
                            f"prefill={mapping['prefill']}, decode={mapping['decode']}"
                        )
                    if command.pool_id is not None:
                        scope = f"pool {command.pool_id}"
                    elif command.target == "both":
                        scope = "all prefill + decode gateways"
                    else:
                        scope = f"all {command.target} gateways"
                    print(f"[CLI] Switching {scope} to '{command.name}' ...")
                    snap = submit(
                        gateway_switch_callback(command.target, command.name, command.pool_id)
                    )
                    print(format_gateway_snapshot(snap))
            elif command.action == "quit":
                server.should_exit = True
                stop_event.set()
                break
        except CommandError as exc:
            print(f"[CLI] {exc}\n{HELP_TEXT}")
        except Exception as exc:
            print(f"[CLI] Operation failed: {exc}\n[CLI] Current scheduler is unchanged.")
