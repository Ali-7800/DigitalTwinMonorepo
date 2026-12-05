"""Click-backed compatibility for the existing research command declarations."""

import sys
from pathlib import Path
from types import SimpleNamespace
import click


class VariadicCommand(click.Command):
    """Accept historical '--option a b' as well as repeated Click options."""

    def parse_args(self, ctx, args):
        variadic = {
            name
            for param in self.params
            if isinstance(param, click.Option) and param.multiple
            for name in param.opts
        }
        expanded = []
        i = 0
        while i < len(args):
            token = args[i]
            expanded.append(token)
            i += 1
            if token in variadic:
                if i >= len(args) or args[i].startswith("--"):
                    raise click.UsageError(f"{token} needs at least one value", ctx)
                expanded.append(args[i])
                i += 1
                while i < len(args) and not args[i].startswith("-"):
                    expanded.extend((token, args[i]))
                    i += 1
        return super().parse_args(ctx, expanded)


class ArgumentParser:
    """Translate legacy declarations into Click parameters, with no argparse runtime."""

    def __init__(self, description=None):
        self.description = description
        self.params = []

    def add_argument(self, *names, **kwargs):
        typ = kwargs.get("type", str)
        if typ is Path:
            typ = click.Path(path_type=Path)
        if "choices" in kwargs:
            typ = click.Choice(kwargs["choices"])
        dest = kwargs.get("dest")
        default = kwargs.get("default")
        common = dict(type=typ, default=default)
        if names[0].startswith("-"):
            declarations = list(names) + ([dest] if dest else [])
            if kwargs.get("action") in ("store_true", "store_false"):
                common.update(
                    is_flag=True, default=kwargs.get("action") == "store_false"
                )
                common.pop("type")
            if kwargs.get("nargs") == "+":
                common.update(multiple=True, default=tuple(default or ()))
            elif isinstance(kwargs.get("nargs"), int):
                common["nargs"] = kwargs["nargs"]
            self.params.append(
                click.Option(
                    declarations,
                    help=kwargs.get("help"),
                    metavar=kwargs.get("metavar"),
                    **common,
                )
            )
        else:
            self.params.append(
                click.Argument(names, required=default is None, **common)
            )

    def parse_args(self, args=None):
        command = VariadicCommand(
            Path(sys.argv[0]).name,
            params=self.params,
            help=self.description,
            callback=lambda **values: SimpleNamespace(**values),
        )
        result = command.main(args=args, standalone_mode=False)
        if not isinstance(result, SimpleNamespace):
            raise SystemExit(0)
        # Legacy code expects mutable lists for multi-value options.
        for param in self.params:
            if isinstance(param, click.Option) and param.multiple:
                setattr(result, param.name, list(getattr(result, param.name)))
        return result

    def error(self, message):
        raise click.ClickException(message)


def invoke(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except click.ClickException as exc:
        exc.show()
        raise SystemExit(exc.exit_code) from exc
