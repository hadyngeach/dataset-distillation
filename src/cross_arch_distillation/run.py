from . import main_dd2018, main_dm, main_gm
from .cli import parse_args
from .utils import get_device, set_seed, setup_run


def main(argv=None):
    args = parse_args(argv)
    try:
        args.device = str(get_device(args.device))
        setup_run(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"Run directory: {args.output_dir}", flush=True)
    set_seed(args.seed)
    methods = {"dm": main_dm.main, "gm": main_gm.main, "dd2018": main_dd2018.main}
    methods[args.method](args)


if __name__ == "__main__":
    main()
