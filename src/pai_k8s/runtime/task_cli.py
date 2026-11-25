"""pai-task: the stage-in / stage-out halves of a Kubernetes task pod.

  pai-task stage-in    PAI_INPUTS (JSON channel->URI), PAI_HYPERPARAMETERS (JSON)
  pai-task stage-out   PAI_OUTPUT_URI; waits for the main container's exit code file,
                       uploads outputs, exits with that code

PAI_ML_ROOT and PAI_STATUS_DIR override the container paths (used by tests).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from pai_k8s import contract, storage


def _log(msg: str) -> None:
    print(f"[pai-task] {msg}", flush=True)


def stage_in() -> int:
    paths = contract.layout(os.environ.get("PAI_ML_ROOT", contract.ML_ROOT))
    inputs = json.loads(os.environ.get("PAI_INPUTS", "{}"))
    hps = json.loads(os.environ.get("PAI_HYPERPARAMETERS", "{}"))
    for key in ("input_data", "input_config", "model", "output_data"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    for channel, uri in sorted(inputs.items()):
        n = storage.store_for(uri).download_prefix(uri, Path(paths["input_data"]) / channel)
        _log(f"channel {channel}: {n} files from {uri}")
    Path(paths["input_config"], contract.HYPERPARAMETERS_FILE).write_text(json.dumps(hps, sort_keys=True))
    # Main may run as a different user than this container: open up what we created.
    # (The mounted emptyDir roots are already world-writable and not ours to chmod.)
    for key in ("input_data", "input_config", "model", "output_data"):
        for root, dirs, _ in os.walk(paths[key]):
            for d in [root, *(os.path.join(root, x) for x in dirs)]:
                try:
                    os.chmod(d, 0o777)
                except PermissionError:
                    pass
    return 0


def stage_out() -> int:
    paths = contract.layout(os.environ.get("PAI_ML_ROOT", contract.ML_ROOT))
    exit_file = Path(os.environ.get("PAI_STATUS_DIR", contract.STATUS_DIR)) / contract.EXIT_CODE_FILE
    output_uri = os.environ["PAI_OUTPUT_URI"]
    timeout = int(os.environ.get("PAI_WAIT_TIMEOUT_SECONDS", "86400"))
    deadline = time.monotonic() + timeout
    while not exit_file.exists():
        if time.monotonic() > deadline:
            _log(f"main did not finish within {timeout}s")
            return 124
        time.sleep(1)
    text = exit_file.read_text().strip()
    code = int(text) if text.lstrip("-").isdigit() else 1
    _log(f"main exited with {code}; uploading outputs to {output_uri}")
    store = storage.store_for(output_uri)
    n = store.upload_dir(Path(paths["model"]), storage.join(output_uri, contract.MODEL_PREFIX))
    m = store.upload_dir(Path(paths["output_data"]), storage.join(output_uri, contract.OUTPUT_PREFIX))
    _log(f"uploaded {n} model files, {m} output files")
    return code


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pai-task")
    parser.add_argument("action", choices=["stage-in", "stage-out"])
    args = parser.parse_args(argv)
    sys.exit(stage_in() if args.action == "stage-in" else stage_out())


if __name__ == "__main__":
    main()
