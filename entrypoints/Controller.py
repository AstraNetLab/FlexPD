import argparse
import logging
import sys
import threading
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from controller.ControllerService import (
    app,
    cli_gateway_status,
    cli_pool_snapshot,
    cli_scheduler_status,
    cli_switch_gateway,
    cli_switch_scheduler,
)
from common.cmd import run_controller_cli
from common.utils.config_loader import load_config


class _AccessLogFilter(logging.Filter):
    """过滤 uvicorn access log 中高频状态上报路径的日志，避免刷屏"""
    def __init__(self, paths):
        super().__init__()
        self.paths = paths

    def filter(self, record):
        msg = record.getMessage()
        return not any(p in msg for p in self.paths)


def main():
    parser = argparse.ArgumentParser(description="Start FlexPD Controller")
    parser.add_argument("-c", "--config", default="../config/controller.yaml", help="Path to YAML configuration file")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(str(config_path))
    app.state.config = config
    app.state.config_path = config_path
    host = config.controller.host
    port = config.controller.port

    # 过滤掉高频状态上报路径的 access log，保留其他请求日志
    logging.getLogger("uvicorn.access").addFilter(_AccessLogFilter(["/v1/pool/status", "/ui", "/ui/api"]))
    print(f"Starting Controller on {host}:{port} with config {config_path}")

    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))
    ready_event = threading.Event()
    stop_event = threading.Event()
    app.state.cli_ready_event = ready_event
    app.state.cli_stop_event = stop_event

    if sys.stdin.isatty():
        cli_thread = threading.Thread(
            target=run_controller_cli,
            kwargs={
                "app": app,
                "server": server,
                "ready_event": ready_event,
                "stop_event": stop_event,
                "switch_callback": cli_switch_scheduler,
                "status_callback": cli_scheduler_status,
                "pools_callback": cli_pool_snapshot,
                "gateway_switch_callback": cli_switch_gateway,
                "gateway_status_callback": cli_gateway_status,
            },
            name="controller-cli",
            daemon=True,
        )
        cli_thread.start()
    else:
        print("Controller CLI disabled (non-interactive stdin)")

    try:
        server.run()
    finally:
        stop_event.set()
        ready_event.set()


if __name__ == "__main__":
    main()
