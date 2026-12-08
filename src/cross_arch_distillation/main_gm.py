import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .artifacts import save_distilled, write_metrics
from .constants import CIFAR_IMAGE_SHAPE
from .data import make_test_loader, make_class_loaders
from .evaluation import evaluate
from .models.factory import make_model, make_evaluation_template, sample_init
from .utils import batch_generator, forward, get_device

logger = logging.getLogger(__name__)


def matching_loss(s_grads, t_grads, device):
    loss = torch.tensor(0.0, device=device)
    for s_grad, t_grad in zip(s_grads, t_grads):
        if s_grad.dim() == 1:
            continue
        s_grad = s_grad.reshape(s_grad.shape[0], -1)
        t_grad = t_grad.reshape(t_grad.shape[0], -1)
        dot_product = torch.sum(
            s_grad * t_grad,
            dim=1
        )
        norm_product = (
            torch.norm(s_grad, dim=1)
            * torch.norm(t_grad, dim=1)
        )
        distance = 1 - dot_product / (norm_product + 1e-6)
        loss += distance.sum()
    return loss


def update_network(template_model, params, images, labels, args):
    train_loader = DataLoader(
        TensorDataset(images.detach(), labels.detach()),
        batch_size=args.network_batch_size,
        shuffle=True,
        num_workers=0,
    )
    for _ in range(args.network_epochs):
        for x, y in train_loader:
            logits = forward(template_model, params, x)
            loss = F.cross_entropy(logits, y)
            grads = torch.autograd.grad(loss, tuple(params.values()))
            params = {
                name: (p - args.theta_lr * g).detach().requires_grad_(True)
                for (name, p), g in zip(params.items(), grads)
            }
    return params


def main(args):
    device = get_device(args.device)

    template_model = make_model(args, device) # initialise cnn
    template_model.eval()
    template_model.requires_grad_(False) # disable gradient calculations
    evaluation_model = make_evaluation_template(template_model, args, device)

    class_loaders = make_class_loaders(args, device)
    class_batches = [
        batch_generator(loader, device) # initialise image batch generator
        for loader in class_loaders
    ]
    test_loader = make_test_loader(args, device)

    images = nn.Parameter(torch.randn(args.num_classes * args.images_per_class, *CIFAR_IMAGE_SHAPE, device=device)) # create synthetic iamges
    labels = torch.arange(args.num_classes, device=device).repeat_interleave(args.images_per_class) # intialise labels
    optimiser = torch.optim.SGD( # intialise image optimiser
        [images],
        lr=args.image_lr,
        momentum=0.5
    )

    mean, std = evaluate(evaluation_model, images, labels, test_loader, args.eval_inits, args, device,
                         batch_size=args.eval_batch_size)
    logger.info(f"iter 0 (before distillation): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "initial", 0, mean=mean, std=std, num_inits=args.eval_inits)
    images_before = images.detach().clone()

    # train images n times
    for k in range(1, args.num_iters + 1):
        losses = []
        params = sample_init(args, device)
        for t in range(args.inner_steps):
            class_losses = []
            optimiser.zero_grad()
            for c in range(args.num_classes):
                x_real, y_real = next(class_batches[c]) # get next CIFAR images
                start = c * args.images_per_class
                end = start + args.images_per_class
                x_synthetic = images[start:end]
                y_synthetic = labels[start:end]

                real_loss = F.cross_entropy(forward(template_model, params, x_real), y_real)
                real_grads = torch.autograd.grad(real_loss, tuple(params.values()))

                synthetic_loss = F.cross_entropy(forward(template_model, params, x_synthetic), y_synthetic)
                synthetic_grads = torch.autograd.grad(synthetic_loss, tuple(params.values()), create_graph=True)

                gradient_matching_loss = matching_loss(synthetic_grads, real_grads, device)
                class_losses.append(gradient_matching_loss.detach())

                gradient_matching_loss.backward(inputs=(images,))

            optimiser.step()
            mean_class_loss = torch.stack(class_losses).mean()
            losses.append(mean_class_loss)

            if t < args.inner_steps - 1:
                params = update_network(template_model, params, images, labels, args)

        mean_loss = torch.stack(losses).mean()
        write_metrics(args, "train", k, loss=mean_loss.item())
        if k % 5 == 0:
            logger.info(f"iter {k}: loss = {mean_loss.item():.4f}")

        if k % args.eval_every == 0:
            mean, std = evaluate(evaluation_model, images, labels, test_loader, args.eval_inits, args, device,
                                 batch_size=args.eval_batch_size)
            logger.info(f"iter {k}: test acc = {mean:.4f} +/- {std:.4f}")
            write_metrics(args, "evaluation", k, mean=mean, std=std, num_inits=args.eval_inits)
            save_distilled(images, f"iter{k}", args, labels=labels)

    # measure total image change
    change = (images.detach() - images_before).abs().mean().item()
    logger.info(f"Mean absolute image change: {change:.8f}")

    # perform final evaluation
    mean, std = evaluate(evaluation_model, images, labels, test_loader, args.final_eval_inits, args, device,
                         batch_size=args.eval_batch_size)
    logger.info(f"FINAL ({args.final_eval_inits} held-out inits): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "final", args.num_iters, mean=mean, std=std, num_inits=args.final_eval_inits)
    save_distilled(images, "final", args, labels=labels)
