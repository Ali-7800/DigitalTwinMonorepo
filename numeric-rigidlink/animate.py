"""Generate a complete material-state replay video with Click."""

from pathlib import Path
import click
from spirob.config import load_config
from run import run_configuration
from spirob.paths import CONFIGS, OUTPUT


@click.command()
@click.option(
    "--config",
    type=click.Path(exists=True, path_type=Path),
    default=CONFIGS,
    show_default=True,
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=OUTPUT / "video",
    show_default=True,
)
@click.option("--fps", type=click.IntRange(min=1), default=15, show_default=True)
@click.option(
    "--speed",
    type=click.FloatRange(min=0, min_open=True),
    default=4.0,
    show_default=True,
)
def main(config, output, fps, speed):
    """Replay a configuration/legacy fit and render posture, strains, and states."""
    try:
        cfg = load_config(config)
        output.mkdir(parents=True, exist_ok=True)
        run_configuration(cfg, output, states=True, video=True, fps=fps, speed=speed)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
