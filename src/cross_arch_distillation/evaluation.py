import logging

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .models.factory import make_eval_model, sample_init
from .utils import forward

logger = logging.getLogger(__name__)


# calculate accuracy
def test_accuracy(template_model, params, test_loader, device):
    correct = 0
    total = 0
    with torch.no_grad(): # stops gradient calculations to reduce memory usage
        for x, y in test_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            preds = forward(template_model, params, x).argmax(dim=1) # get indices of predicted classes
            correct += (preds == y).sum().item() # count correct predictions
            total += y.numel() # add to total images predicted
    return correct / total


# evaluates synthetic data performance on randomly intialised networks
def evaluate(template_model, images, labels, test_loader, num_inits, args, device,
             model_factory=make_eval_model, *, batch_size=None):
    accs = []
    train_accs = []
    images_eval = images.detach()
    # GM opts into shuffled minibatches. Keep the existing full-batch DM path.
    train_loader = None
    if batch_size is not None:
        train_loader = DataLoader(
            TensorDataset(images_eval, labels.detach()),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        )
    for _ in range(num_inits):
        params = sample_init(args, device, model_factory)
        optimiser = torch.optim.SGD(
            list(params.values()),
            lr=args.theta_lr,
            momentum=0.9,
            weight_decay=0.0005
        )
        for epoch in range(args.eval_epochs + 1):
            batches = train_loader if train_loader is not None else ((images_eval, labels),)
            for x, y in batches:
                optimiser.zero_grad(set_to_none=True)
                logits = forward(template_model, params, x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                optimiser.step()
            if epoch == args.eval_epochs // 2 + 1:
                optimiser = torch.optim.SGD(
                    list(params.values()),
                    lr=args.theta_lr*0.1,
                    momentum=0.9,
                    weight_decay=0.0005
                )
        with torch.no_grad():
            train_preds = forward(template_model, params, images_eval).argmax(dim=1)
            train_acc = ((train_preds == labels).float().mean().item())
        test_acc = test_accuracy(template_model, params, test_loader, device)
        train_accs.append(train_acc)
        accs.append(test_acc)
    accs_t = torch.tensor(accs)
    logger.info(
        "Evaluation: train acc = %.4f, test acc = %.4f",
        sum(train_accs) / len(train_accs),
        accs_t.mean().item()
    )
    return accs_t.mean().item(), accs_t.std(unbiased=False).item() # return mean and std
