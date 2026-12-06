import logging
import random
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.func import functional_call
import numpy as np


def get_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(requested)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid device: {requested}") from error
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use auto, cpu, cuda, or a CUDA device such as cuda:0")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable")
    return device


# set random seeds for reproducibility
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# runs model with supplied params
def forward(model, params, x):
    return functional_call(model, params, (x,))


# infinite generator of image batches
def batch_generator(loader, device):
    while True:
        for images, labels in loader:
            yield images.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def configure_logging(filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        filename=filename,
        force=True
    )


def setup_run(args):
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        directory = Path("runs") / f"{args.method}_seed{args.seed}_{timestamp}"
    else:
        directory = Path(args.output_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=False)
    args.output_dir = str(directory.resolve())
    args.checkpoint_dir = str(directory.resolve() / "checkpoints")
    args.image_dir = str(directory.resolve() / "images")
    Path(args.checkpoint_dir).mkdir()
    Path(args.image_dir).mkdir()
    args.data_root = str(Path(args.data_root).expanduser().resolve())
    with (directory / "args.json").open("x") as file:
        json.dump(vars(args), file, indent=2)
        file.write("\n")
    configure_logging(directory / "run.log")
