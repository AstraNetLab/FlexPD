import argparse
import logging
import uvicorn

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gateway.decode.GatewayService import app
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
    parser = argparse.ArgumentParser(description="Start FlexPD Decode Gateway")
    parser.add_argument("-c", "--config", default="../config/gatewayD.yaml", help="Path to YAML configuration file")
    args = parser.parse_args()
    config = load_config(args.config)
    app.state.config = config
    host = config.decode.host
    port = config.decode.port
    # 过滤掉高频实例状态上报路径的 access log，保留其他请求日志
    logging.getLogger("uvicorn.access").addFilter(_AccessLogFilter(["/v1/instance/status", "/ui", "/ui/api", "/health"]))
    print(f"Starting Decode Gateway on {host}:{port} with config {args.config}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()