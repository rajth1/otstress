"""Command line for otstress."""

import argparse

from . import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="otstress", description=__doc__)
    parser.add_argument("--version", action="version", version=f"otstress {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
