import logging
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .artifacts import save_distilled, write_metrics
from .data import make_test_loader, make_class_loaders
from .evaluation import evaluate
from .models.factory import make_model, make_evaluation_template
from .utils import batch_generator, get_device
from .dsa import DiffAugment, ParamDiffAug

logger = logging.getLogger(__name__)


# create cnn and return model
def sample_embedding_model(args, device):
    model = make_model(args, device)

    model.eval()
    model.requires_grad_(False)

    return model


# calculate distance between real features and synthetic features
def matching_loss(real_features, synthetic_features):
    return F.mse_loss(
        real_features.mean(dim=0),
        synthetic_features.mean(dim=0),
        reduction="sum"
    )


# replaced with paper augmentation
def siamese_augment(x_real, x_synthetic):
    # sample random augmentation parameters
    angle = random.uniform(-15, 15) * math.pi / 180
    scale = random.uniform(0.9, 1.1)
    tx = random.uniform(-0.1, 0.1)
    ty = random.uniform(-0.1, 0.1)
    flip = -1 if random.random() < 0.5 else 1

    # construct the affine transformation matrix
    theta = torch.tensor([
        [flip * scale * math.cos(angle), -scale * math.sin(angle), tx],
        [flip * scale * math.sin(angle), scale * math.cos(angle), ty]
    ], device=x_real.device, dtype=x_real.dtype)

    def apply(x):
        batch_theta = theta.unsqueeze(0).expand(x.size(0), -1, -1)
        grid = F.affine_grid(
            batch_theta, x.size(), align_corners=False
        )
        return F.grid_sample(
            x, grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False
        )
    return apply(x_real), apply(x_synthetic)


def main(args):
    device = get_device(args.device)
    dsa_param = ParamDiffAug()
    dsa_param.aug_mode = "S" # configure augmentation

    template_model = make_model(args, device) # initialise cnn
    template_model.eval()
    template_model.requires_grad_(False) # disable gradient calculations
    evaluation_model = make_evaluation_template(template_model, args, device)

    class_loaders = make_class_loaders(args, device)
    class_batches = [
        batch_generator(loader, device) # initialise image batch generator
        for loader in class_loaders
    ] # create a loader for each class
    test_loader = make_test_loader(args, device)

    initial_images = []
    # choose real images to initialise synthetic images, instead of random noise
    for c in range(args.num_classes):
        x_real, _ = next(class_batches[c])
        selected = x_real[:args.images_per_class]
        initial_images.append(selected)
    images = nn.Parameter(torch.cat(initial_images, dim=0).clone()) # create synthetic iamges
    labels = torch.arange(args.num_classes, device=device).repeat_interleave(args.images_per_class) # intialise labels

    optimiser = torch.optim.SGD( # intialise image optimiser
        [images],
        lr=args.image_lr,
        momentum=0.5
    )

    mean, std = evaluate(evaluation_model, images, labels, test_loader, args.eval_inits, args, device) # evaluate initial synthetic images
    logger.info(f"iter 0 (before distillation): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "initial", 0, mean=mean, std=std, num_inits=args.eval_inits)
    images_before = images.detach().clone()

    # train images n times
    for k in range(1, args.num_iters + 1):
        model = sample_embedding_model(args, device) # sample a randomly initialised cnn
        optimiser.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        
        for c in range(args.num_classes):
            x_real, _ = next(class_batches[c]) # get next CIFAR images
            start = c * args.images_per_class
            end = start + args.images_per_class
            x_synthetic = images[start:end]
            aug_seed = random.randrange(100_000)
            x_real_aug = DiffAugment(
                x_real,
                strategy=args.dsa_strategy,
                seed=aug_seed,
                param=dsa_param,
            )
            x_synthetic_aug = DiffAugment(
                x_synthetic,
                strategy=args.dsa_strategy,
                seed=aug_seed,
                param=dsa_param,
            ) # get matching augmentations for real and synthetic images
            with torch.no_grad():
                real_features = model.embed(x_real_aug)
            synthetic_features = model.embed(x_synthetic_aug)

            total_loss += matching_loss(real_features, synthetic_features)

        total_loss.backward()
        optimiser.step()
        write_metrics(args, "train", k, loss=total_loss.item())

        if k % 5 == 0:
            logger.info(f"iter {k}: loss = {total_loss.item():.4f}")

        if k % args.eval_every == 0:
            mean, std = evaluate(evaluation_model, images, labels, test_loader, args.eval_inits, args, device)
            logger.info(f"iter {k}: test acc = {mean:.4f} +/- {std:.4f}")
            write_metrics(args, "evaluation", k, mean=mean, std=std, num_inits=args.eval_inits)
            save_distilled(images, f"iter{k}", args, labels=labels)

    # measure total image change
    change = (images.detach() - images_before).abs().mean().item()
    logger.info(f"Mean absolute image change: {change:.8f}")

    # perform final evaluation
    mean, std = evaluate(evaluation_model, images, labels, test_loader, args.final_eval_inits, args, device)
    logger.info(f"FINAL ({args.final_eval_inits} held-out inits): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "final", args.num_iters, mean=mean, std=std, num_inits=args.final_eval_inits)
    save_distilled(images, "final", args, labels=labels)
