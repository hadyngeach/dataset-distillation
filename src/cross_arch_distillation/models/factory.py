from .convnet import ConvNet
from .alex_cifar_net import AlexCifarNet
from ..constants import CIFAR_IMAGE_SHAPE


def make_convnet(args, device):
    model = ConvNet(
        channel=CIFAR_IMAGE_SHAPE[0],
        num_classes=args.num_classes,
        net_width=getattr(args, "net_width", 128),
        net_depth=getattr(args, "net_depth", 3),
        net_act="relu",
        net_norm="instancenorm",
        net_pooling="avgpooling",
        im_size=CIFAR_IMAGE_SHAPE[1:]
    ).to(device)
    return model


def make_model(args, device, model_name=None):
    model_name = model_name or args.model
    if model_name == "convnet":
        return make_convnet(args, device)
    if model_name == "alex_cifar_net":
        return AlexCifarNet(args).to(device)
    raise ValueError(f"Unknown model: {model_name}")


def make_eval_model(args, device):
    return make_model(args, device, args.eval_model)


def make_evaluation_template(template_model, args, device):
    if args.model == args.eval_model:
        return template_model
    model = make_eval_model(args, device)
    model.eval()
    model.requires_grad_(False)
    return model


def sample_parameters(model):
    return {
        name: p.detach().clone().requires_grad_(True)
        for name, p in model.named_parameters()
    }


def sample_init(args, device, model_factory=make_model):
    return sample_parameters(model_factory(args, device))
