"""Run KinVoice on the local machine."""
import argparse
import os
from pathlib import Path

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Run KinVoice locally")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    os.environ.setdefault("KINVOICE_MODE", "offline")
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    uvicorn.run("app.main:app", host="127.0.0.1", port=args.port,
                app_dir=str(Path(__file__).resolve().parent / "backend"), access_log=False)


if __name__ == "__main__":
    main()
