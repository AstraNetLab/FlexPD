import argparse
import uvicorn

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from instance.InstanceService import app
from common.utils.config_loader import load_config

def main():
    parser = argparse.ArgumentParser(description="Start FlexPD Instance Manager")
    parser.add_argument("-c", "--config", default="config/instance.yaml", help="Path to YAML configuration file")
    args = parser.parse_args()
    config = load_config(args.config)
    app.state.config = config
    host = config.instance.host
    port = config.instance.port
    print(f"Starting Instance Manager on {host}:{port} with config {args.config}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()