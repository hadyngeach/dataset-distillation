import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .constants import CIFAR_MEAN, CIFAR_STD_MATCHING


def make_transform(std=CIFAR_STD_MATCHING):
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=CIFAR_MEAN,
            std=std,
        ),
    ])


def make_dataset(data_root, train, std=CIFAR_STD_MATCHING):
    return datasets.CIFAR10(
        root=data_root,
        train=train,
        download=True,
        transform=make_transform(std)
    )


# load training dataset
def make_class_loaders(args, device, std=CIFAR_STD_MATCHING):
    train_dataset = make_dataset(args.data_root, train=True, std=std)

    targets = torch.tensor(train_dataset.targets)
    class_loaders = []
    for c in range(args.num_classes):
        indices = torch.where(targets == c)[0].tolist()
        class_dataset = Subset(train_dataset, indices)
        # retrieves batches of images for a class
        train_loader = DataLoader(
            class_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=getattr(args, "num_workers", 2),
            pin_memory=(device.type == "cuda"),
            drop_last=False
        )
        class_loaders.append(train_loader)

    return class_loaders


# load training dataset
def make_train_loader(args, device, std=CIFAR_STD_MATCHING):
    train_dataset = make_dataset(args.data_root, train=True, std=std)

    # retrieves batches of images
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=getattr(args, "num_workers", 2),
        pin_memory=(device.type == "cuda"),
    )

    return train_loader


# load test dataset
def make_test_loader(args, device, std=CIFAR_STD_MATCHING):
    test_dataset = make_dataset(args.data_root, train=False, std=std)

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=getattr(args, "num_workers", 2),
        pin_memory=(device.type == "cuda")
    )

    return test_loader
