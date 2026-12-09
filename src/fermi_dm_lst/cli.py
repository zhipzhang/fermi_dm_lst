"""Command-line interface for ``fermi-dm-lst``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from . import __version__
from .catalog.cli import register_catalog_subparser
from .init.cli import register_init_subcommands


def _not_implemented(args: argparse.Namespace) -> int:
    stage = args.command
    print(f"[fermi-dm-lst] Stage '{stage}' is not implemented yet.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="fermi-dm-lst",
        description=(
            "Fermi-LAT dark matter subhalo search and LST/CTAO observation simulation toolkit."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<stage>")

    register_catalog_subparser(subparsers)

    init_parser = subparsers.add_parser(
        "init",
        help="Stage 1: stage inputs, extract per-target photons, and build/merge global ltcubes.",
    )
    register_init_subcommands(init_parser)

    try:
        from .lat.cli import register_lat_subparser
    except ImportError:
        lat_parser = subparsers.add_parser(
            "lat",
            help="Stage 2: Fermi-LAT likelihood analysis (pending trackyou migration).",
        )
        lat_parser.set_defaults(handler=_not_implemented)
    else:
        register_lat_subparser(subparsers)

    mwl_parser = subparsers.add_parser(
        "mwl",
        help="Stage 3 (planned): multi-wavelength catalog cross-matching and sky-map overlays.",
    )
    mwl_parser.set_defaults(handler=_not_implemented)

    lst_parser = subparsers.add_parser(
        "lst",
        help="Stage 4 (planned): gammapy LST-1 / 4-LST observation simulations.",
    )
    lst_parser.set_defaults(handler=_not_implemented)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
