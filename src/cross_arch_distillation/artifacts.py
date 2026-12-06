import os
import csv

import torch
from torchvision.utils import save_image

from .constants import CIFAR_MEAN, CIFAR_STD_MATCHING


# undo image normalisation for saving
def unnormalise(x, std=CIFAR_STD_MATCHING):
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


# save images and checkpoints
def save_distilled(images, tag, args, std=CIFAR_STD_MATCHING, **tensors):
    save_image(
        unnormalise(images.detach(), std),
        os.path.join(args.image_dir, f"distilled_{tag}.png"),
        nrow=args.num_classes,  # one row per step, one column per class
    )
    torch.save(
        {"images": images.detach().cpu(), **{name: tensor.detach().cpu() for name, tensor in tensors.items()}},
        os.path.join(args.checkpoint_dir, f"distilled_{tag}.pt"),
    )


def write_metrics(args, event, iteration, loss=None, mean=None, std=None, num_inits=None):
    filename = os.path.join(args.output_dir, "metrics.csv")
    fields = ("event", "iteration", "loss", "eval_model", "eval_inits",
              "test_accuracy_mean", "test_accuracy_std")
    new_file = not os.path.exists(filename)
    with open(filename, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(dict(zip(fields, (event, iteration, loss, args.eval_model, num_inits, mean, std))))
