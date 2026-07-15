#!/usr/bin/env python3
"""
多服务启动器 - 同时启动多个服务端程序，支持独立工作目录和环境变量，
合并所有子进程输出到控制台，并将用户输入广播给所有服务。
"""

import asyncio
import os
import sys
import argparse
from asyncio.subprocess import Process, create_subprocess_exec, PIPE
from typing import List, Optional, Dict, Tuple
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from settings.settings import *


class ServiceProcess:
    def __init__(
        self,
        name: str,
        cmd: List[str],
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        add_prefix: bool = False,
    ):
        self.name = name
        self.cmd = cmd
        self.cwd = cwd
        self.env = env
        self.add_prefix = add_prefix
        self.proc: Optional[Process] = None

    async def start(self) -> None:
        self.proc = await create_subprocess_exec(
            *self.cmd,
            stdin=PIPE,
            stdout=PIPE,
            stderr=PIPE,
            cwd=self.cwd,
            env=self.env,
        )
        asyncio.create_task(self._read_stream(self.proc.stdout, ""))
        asyncio.create_task(self._read_stream(self.proc.stderr, "[*]"))

    async def _read_stream(self, stream: asyncio.StreamReader, stream_type: str) -> None:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode().rstrip()
            if self.add_prefix:
                prefix = f"[{self.name}]{stream_type}"
                print(f"{prefix} {text}")
            else:
                print(text)

    async def write_stdin(self, data: bytes) -> None:
        if self.proc and self.proc.stdin and self.proc.returncode is None:
            try:
                self.proc.stdin.write(data)
                await self.proc.stdin.drain()
            except (BrokenPipeError, RuntimeError):
                pass

    async def wait(self) -> int:
        return await self.proc.wait() if self.proc else 0

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def terminate(self) -> None:
        if self.is_running():
            self.proc.terminate()


class MultiLauncher:
    def __init__(
        self,
        configs: List[Tuple[str, List[str], Optional[str], Optional[Dict[str, str]]]],
        add_prefix: bool = False,
    ):
        self.add_prefix = add_prefix
        self.services = [
            ServiceProcess(name, cmd, cwd, env, add_prefix=add_prefix)
            for name, cmd, cwd, env in configs
        ]

    async def run(self) -> None:
        for svc in self.services:
            await svc.start()

        input_task = asyncio.create_task(self._broadcast_input())
        try:
            await asyncio.gather(*[svc.wait() for svc in self.services], return_exceptions=True)
        finally:
            input_task.cancel()
            try:
                await input_task
            except asyncio.CancelledError:
                pass
            for svc in self.services:
                if svc.is_running():
                    svc.terminate()
            await asyncio.gather(*[svc.wait() for svc in self.services], return_exceptions=True)

    async def _broadcast_input(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            line = line.rstrip()
            if line.lower() == "quit":
                break
            for svc in self.services:
                if svc.is_running():
                    await svc.write_stdin((line + "\n").encode())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多服务启动器")
    parser.add_argument("--ip", default=InstancePConfig.HOST, help="服务绑定的 IP 地址")
    parser.add_argument("--port", type=int, default=InstancePConfig.BASE_PORT, help="基础端口")
    parser.add_argument("--gateway_ip", "-gh", type=str, default=GatewayPConfig.HOST, help="Prefill池IP")
    parser.add_argument("--gateway_port", "-gp", type=int, default=GatewayPConfig.BASE_PORT, help="Prefill池Port")
    parser.add_argument("--kdn", type=str, default=f"{KDNConfig.HOST}:{KDNConfig.PORT}", help="拓扑发现目标KDN地址（逗号分隔）")
    parser.add_argument("--add-prefix", action="store_true", help="为子进程输出添加 [服务名] 前缀")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = Path(__file__).resolve().parents[1]
    cr_dir = root_dir / "CacheRoute"
    pd_dir = root_dir / "PDSched"

    # 基础环境（不设置 PYTHONPATH）
    base_env = os.environ.copy()

    pd_env = base_env.copy()
    cr_env = base_env.copy()

    cr_env["PROXY_CP_URL"] = f"http://{args.gateway_ip}:{args.gateway_port + CR_CP_OFFSET}"
    cr_env["INSTANCE_CP_HOST"] = args.ip
    cr_env["INSTANCE_CP_PORT"] = str(args.port + CR_CP_OFFSET)
    cr_env["VLLM_BASE_URL"] = f"http://{args.ip}:{args.port + VLLM_OFFSET}"

    pd_cmd = [sys.executable, "-u", "entrypoints/instanceP.py"]
    pd_cmd.extend(["--host", args.ip])
    pd_cmd.extend(["--port", str(args.port + PD_OFFSET)])
    pd_cmd.extend(["--vllm_port", str(args.port + VLLM_OFFSET)])
    pd_cmd.extend(["--gateway", f"{args.gateway_ip}:{args.gateway_port + PD_OFFSET}"])

    cr_cmd = [sys.executable, "-u", "test/demo_instance.py"]
    cr_cmd.extend(["--host", args.ip])
    cr_cmd.extend(["--port", str(args.port + CR_OFFSET)])
    cr_cmd.extend(["--kdn-targets", args.kdn])

    services_config = [
        ("PDSched", pd_cmd, str(pd_dir), pd_env),
        ("CacheRoute", cr_cmd, str(cr_dir), cr_env),
    ]

    launcher = MultiLauncher(services_config, add_prefix=args.add_prefix)
    try:
        asyncio.run(launcher.run())
    except KeyboardInterrupt:
        print("\n[Launcher] 收到 KeyboardInterrupt，正在退出...")


if __name__ == "__main__":
    main()