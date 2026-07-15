"""
demo_user_gateway.py

启动用户侧网关服务，用于根据请求中的 `rag` 字段将请求分发到不同的控制器。
- 如果 payload 中包含 `rag` 字段，转发到 CacheRoute 控制器（知识注入分支）
- 否则转发到 PDSched 控制器（FlexPD分支）
"""

import uvicorn
import sys
import argparse
import os

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from settings.settings import GatewayUserConfig, ControllerConfig

from proxy.proxy import app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run FlexPD User Gateway")
    parser.add_argument(
        "--host",
        type=str,
        default=GatewayUserConfig.HOST,
        help=f"user gateway listen host (default: {GatewayUserConfig.HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=GatewayUserConfig.PORT,
        help=f"user gateway listen port (default: {GatewayUserConfig.PORT})",
    )
    parser.add_argument(
        "--cr",
        type=str,
        default=f"{ControllerConfig.HOST}:{ControllerConfig.CR_PORT}",
        help=f"CacheRoute controller URL (default: {ControllerConfig.HOST}:{ControllerConfig.CR_PORT})",
    )
    parser.add_argument(
        "--pd",
        type=str,
        default=f"{ControllerConfig.HOST}:{ControllerConfig.PD_PORT}",
        help=f"PDSched controller URL (default: {ControllerConfig.HOST}:{ControllerConfig.PD_PORT})",
    )
    args = parser.parse_args()

    app.state.CacheRoute = args.cr if args.cr else f"{ControllerConfig.HOST}:{ControllerConfig.CR_PORT}"
    app.state.PDSched = args.pd if args.pd else f"{ControllerConfig.HOST}:{ControllerConfig.PD_PORT}"

    uvicorn.run(app, host=args.host, port=args.port, reload=False)