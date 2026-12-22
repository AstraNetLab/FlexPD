# run_gateway.py
import argparse
import uvicorn
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


from gateway.user.GatewayService import app
from common.utils.config_loader import load_config

def main():
    parser = argparse.ArgumentParser(description="Start FlexPD UserGateway")
    parser.add_argument(
        "-c", "--config",
        default="../config/gatewayU.yaml",
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 将配置注入到 app.state 中
    app.state.config = config

    # 从配置中读取 host 和 port
    host = config.gateway.host
    port = config.gateway.port

    print(f"Starting UserGateway on {host}:{port} with config from {args.config}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()