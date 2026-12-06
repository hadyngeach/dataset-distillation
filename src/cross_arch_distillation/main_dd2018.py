import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .artifacts import save_distilled, write_metrics
from .constants import CIFAR_IMAGE_SHAPE, CIFAR_STD_DD2018
from .data import make_test_loader, make_train_loader
from .evaluation import test_accuracy
from .models.factory import make_model, make_eval_model, make_evaluation_template, sample_parameters
from .utils import batch_generator, forward, get_device

logger = logging.getLogger(__name__)


# use Xavier initialisation to initialise cnn weights
def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias) # no bias


# create cnn and return params
def sample_init(args, device, model_factory=make_model):
    model = model_factory(args, device)
    model.apply(init_weights)
    return sample_parameters(model)


# checks gradient existence
def report_grad(name, g):
    if g is None:
        logger.warning(f"{name}.grad is None")
        return
    logger.debug(
        f"{name}.grad: abs sum = {g.abs().sum().item():.6f}, "
        f"finite = {torch.isfinite(g).all().item()}"
    )


# simulates training neural network on synthetic data
def unroll(template_model, params, images, labels, raw_lrs, args):
    for e in range(args.epochs):
        for s in range(args.steps):
            x = images[s * args.num_classes:(s + 1) * args.num_classes]
            y = labels[s * args.num_classes:(s + 1) * args.num_classes]

            logits = forward(template_model, params, x) # passes synthetic images through cnn
            loss = F.cross_entropy(logits, y) # calculates cross entropy loss
            grads = torch.autograd.grad(loss, list(params.values()), create_graph=True) # calculates gradient of loss

            lr = F.softplus(raw_lrs[e, s]) # use softplus to optimise learning rate
            params = { # update network params
                name: p - lr * g
                for (name, p), g in zip(params.items(), grads)
            }
    return params


# simulates training neural network on synthetic data (for evaluation)
def unroll_eval(template_model, params, images, labels, raw_lrs, args):
    images = images.detach() # don't calculate gradients
    lrs = F.softplus(raw_lrs.detach())
    params = {k: v.detach().requires_grad_(True) for k, v in params.items()} # detach params

    for e in range(args.epochs):
        for s in range(args.steps):
            x = images[s * args.num_classes:(s + 1) * args.num_classes]
            y = labels[s * args.num_classes:(s + 1) * args.num_classes]

            logits = forward(template_model, params, x)
            loss = F.cross_entropy(logits, y)
            grads = torch.autograd.grad(loss, list(params.values()))

            params = {
                name: (p - lrs[e, s] * g).detach().requires_grad_(True)
                for (name, p), g in zip(params.items(), grads)
            }
    return {k: v.detach() for k, v in params.items()}


# evaluates synthetic data performance on randomly intialised networks
def evaluate(template_model, images, labels, raw_lrs, test_loader, num_inits, args, device, model_factory=make_eval_model):
    accs = []
    for _ in range(num_inits):
        params = sample_init(args, device, model_factory)
        final = unroll_eval(template_model, params, images, labels, raw_lrs, args) # create and train cnn on images
        accs.append(test_accuracy(template_model, final, test_loader, device)) # record accuracy
    accs_t = torch.tensor(accs)
    return accs_t.mean().item(), accs_t.std(unbiased=False).item() # return mean and std


def main(args):
    device = get_device(args.device)

    template_model = make_model(args, device) # initialise cnn
    template_model.eval()
    template_model.requires_grad_(False) # disable gradient calculations
    evaluation_model = make_evaluation_template(template_model, args, device)

    train_loader = make_train_loader(args, device, std=CIFAR_STD_DD2018)
    test_loader = make_test_loader(args, device, std=CIFAR_STD_DD2018)
    real_batches = batch_generator(train_loader, device) # initialise image batch generator

    images = torch.randn(args.steps * args.num_classes, *CIFAR_IMAGE_SHAPE, device=device, requires_grad=True) # create synthetic iamges
    labels = torch.arange(args.num_classes, device=device).repeat(args.steps) # intialise labels
    raw_lrs = torch.full( # initalise learning rates
        (args.epochs, args.steps),
        math.log(math.exp(args.init_lr) - 1),
        device=device,
        requires_grad=True
    )
    optimiser = torch.optim.Adam( # intialise image optimiser
        [images, raw_lrs],
        lr=args.lr,
        betas=args.betas
    )
    scheduler = torch.optim.lr_scheduler.StepLR( # intialise scheduler that halves learning rate
        optimiser, 
        step_size=args.decay_epochs * len(train_loader),
        gamma=args.decay_factor
    )
    mean, std = evaluate(evaluation_model, images, labels, raw_lrs, test_loader, args.eval_inits, args, device) # evaluate initial synthetic images
    logger.info(f"iter 0 (before distillation): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "initial", 0, mean=mean, std=std, num_inits=args.eval_inits)
    images_before = images.detach().clone()

    # train images n times
    for i in range(1, args.num_iters + 1):
        x_real, y_real = next(real_batches) # get next CIFAR images
        optimiser.zero_grad() # clear gradients
        losses = []
        # train INITS_PER_ITER randomly initialised networks
        for _ in range(args.inits_per_iter):
            params = sample_init(args, device)
            final = unroll(template_model, params, images, labels, raw_lrs, args)
            outer_loss = F.cross_entropy(forward(template_model, final, x_real), y_real)
            losses.append(outer_loss)
        total_loss = torch.stack(losses).mean() # calculate average losss of cnns
        total_loss.backward() # calculate loss gradients by backpropagation
        optimiser.step() # update images and lrs
        scheduler.step()
        write_metrics(args, "train", i, loss=total_loss.item())
        if i % 5 == 0:
            lrs = F.softplus(raw_lrs.detach())
            logger.info(
                f"iter {i}: loss = {total_loss.item():.4f}, "
                f"lr range = [{lrs.min().item():.4f}, {lrs.max().item():.4f}]"
            )

        if i % args.eval_every == 0:
            mean, std = evaluate(evaluation_model, images, labels, raw_lrs, test_loader, args.eval_inits, args, device)
            logger.info(f"iter {i}: test acc = {mean:.4f} +/- {std:.4f}")
            write_metrics(args, "evaluation", i, mean=mean, std=std, num_inits=args.eval_inits)
            save_distilled(images, f"iter{i}", args, std=CIFAR_STD_DD2018, raw_lrs=raw_lrs)

    # measure total image change
    change = (images.detach() - images_before).abs().mean().item()
    logger.info(f"Mean absolute image change: {change:.8f}")

    # perform final evaluation
    mean, std = evaluate(evaluation_model, images, labels, raw_lrs, test_loader, args.final_eval_inits, args, device)
    logger.info(f"FINAL ({args.final_eval_inits} held-out inits): test acc = {mean:.4f} +/- {std:.4f}")
    write_metrics(args, "final", args.num_iters, mean=mean, std=std, num_inits=args.final_eval_inits)
    save_distilled(images, "final", args, std=CIFAR_STD_DD2018, raw_lrs=raw_lrs)
