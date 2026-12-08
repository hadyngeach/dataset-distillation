import argparse
import math


def add_common_args(parser, model, batch_size):
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--output-dir", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=10) # for CIFAR 10
    parser.add_argument("--batch-size", type=int, default=batch_size) # number of CIFAR 10 images loaded
    parser.add_argument("--num-iters", type=int, default=1000)  # Outer loop (K)
    parser.add_argument("--eval-every", type=int, default=50) # evaluate every n outer iterations
    parser.add_argument("--eval-inits", type=int, default=10) # n networks used for intermediate evaluation
    parser.add_argument("--final-eval-inits", type=int, default=200) # paper uses 200 for the final evaluation
    parser.add_argument("--model", choices=("convnet", "alex_cifar_net"), default=model)
    parser.add_argument("--eval-model", choices=("convnet", "alex_cifar_net"))
    parser.add_argument("--net-width", type=int, default=128)
    parser.add_argument("--net-depth", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")


def add_matching_args(parser, image_lr):
    parser.add_argument("--images-per-class", type=int, default=1)
    parser.add_argument("--image-lr", type=float, default=image_lr)  # Synthetic image LR
    parser.add_argument("--theta-lr", type=float, default=0.01) # Network LR
    parser.add_argument("--eval-epochs", type=int, default=300)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Dataset distillation experiments")
    methods = parser.add_subparsers(dest="method", required=True)
    for method, description, model, batch_size in (
        ("dm", "Distribution matching", "convnet", 256),
        ("gm", "Gradient matching", "convnet", 256),
        ("dd2018", "2018 dataset distillation", "alex_cifar_net", 1024),
    ):
        subparser = methods.add_parser(method, help=description, description=description)
        add_common_args(subparser, model, batch_size)
        if method in ("dm", "gm"):
            add_matching_args(subparser, image_lr=1.0 if method == "dm" else 0.1)
        if method == "dm":
            subparser.add_argument("--dsa-strategy", type=str, default="color_crop_cutout_flip_scale_rotate")
        elif method == "gm":
            subparser.add_argument("--inner-steps", type=int,
                                   help="matching rounds per sampled network (default: IPC schedule)")
            subparser.add_argument("--network-epochs", "--theta-steps", dest="network_epochs", type=int,
                                   help="network-training epochs between matches (default: IPC schedule); "
                                        "--theta-steps is an alias and now counts epochs")
            subparser.add_argument("--network-batch-size", type=int, default=256)
            subparser.add_argument("--eval-batch-size", type=int, default=256)
        else:
            subparser.add_argument("--steps", type=int, default=10)
            subparser.add_argument("--epochs", type=int, default=3)
            subparser.add_argument("--inits-per-iter", type=int, default=4) # train n randomly initialised cnns on synthetic data
            subparser.add_argument("--init-lr", type=float, default=0.001) # learning rate for training cnns on synthetic data
            subparser.add_argument("--lr", type=float, default=0.01) # learning rate used by adam to change synthetic images
            subparser.add_argument("--betas", type=float, nargs=2, default=(0.5, 0.999)) # used by adam
            subparser.add_argument("--decay-epochs", type=int, default=40)
            subparser.add_argument("--decay-factor", type=float, default=0.5)

    args = parser.parse_args(argv)
    args.eval_model = args.eval_model or args.model
    if args.method == "gm":
        schedules = {1: (1, 1), 10: (10, 50), 20: (20, 25),
                     30: (30, 20), 40: (40, 15), 50: (50, 10)}
        schedule = schedules.get(args.images_per_class)
        if schedule is None and (args.inner_steps is None or args.network_epochs is None):
            parser.error("GM needs explicit --inner-steps and --network-epochs for IPC values "
                         "outside 1, 10, 20, 30, 40, 50")
        if args.inner_steps is None:
            args.inner_steps = schedule[0]
        if args.network_epochs is None:
            args.network_epochs = schedule[1]
    for name in ("num_classes", "batch_size", "eval_every", "eval_inits", "final_eval_inits",
                 "net_width", "images_per_class", "inner_steps", "network_epochs",
                 "network_batch_size", "eval_batch_size", "steps",
                 "epochs", "inits_per_iter", "decay_epochs"):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("num_iters", "num_workers", "eval_epochs"):
        if hasattr(args, name) and getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative")
    for name in ("image_lr", "theta_lr", "lr", "init_lr", "decay_factor"):
        if hasattr(args, name):
            value = getattr(args, name)
            if not math.isfinite(value) or value < 0 or (name in ("init_lr", "decay_factor") and value == 0):
                parser.error(f"--{name.replace('_', '-')} has an invalid value")
    if not 1 <= args.num_classes <= 10:
        parser.error("--num-classes must be between 1 and 10 for CIFAR-10")
    if not 1 <= args.net_depth <= 5:
        parser.error("--net-depth must be between 1 and 5 for these 32x32 ConvNet experiments")
    if args.method == "dm":
        if args.model != "convnet":
            parser.error("DM requires a model with embed(); use --model convnet. AlexCifarNet is supported with --eval-model.")
        if args.images_per_class > args.batch_size:
            parser.error("DM requires --batch-size to be at least --images-per-class for real-image initialization")
        if args.dsa_strategy not in ("", "None", "none") and not set(args.dsa_strategy.split("_")).issubset(
            {"color", "crop", "cutout", "flip", "scale", "rotate"}
        ):
            parser.error("--dsa-strategy contains an unknown augmentation")
    if args.method == "dd2018" and any(not 0 <= beta < 1 for beta in args.betas):
        parser.error("--betas must be between 0 (inclusive) and 1 (exclusive)")
    return args
