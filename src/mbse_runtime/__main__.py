# SPDX-License-Identifier: Apache-2.0
"""`python -m mbse_runtime <package> [activity] [flags]`: runs an exported package as `python -m <package>` does.

The package is loaded from its model.json (`ir.load`); with `--code scripted` (MBSE_CODE=scripted, the IDE's dry run)
its user code answers from the dry-run answers and none of its `steps` or `capabilities` is imported. The flags are the
package's own (`cli.parse`).

`python -m mbse_runtime --ide HOST:PORT [--reuse]`, without a package, is the warm process (`warm`): it connects to
the IDE and runs the package a `load` command names.
"""

from __future__ import annotations

import sys

from mbse_runtime import cli

USAGE = "usage: python -m mbse_runtime <package> [activity] [--code scripted] [--model M] [--config PATH] [--events PATH] [--ide HOST:PORT]"


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and (args[0] == "--ide" or args[0].startswith("--ide=")):
        address = args[0].split("=", 1)[1] if "=" in args[0] else (args[1] if len(args) > 1 else "")
        rest = args[1:] if "=" in args[0] else args[2:]
        if not address or any(arg != "--reuse" for arg in rest):
            print("usage: python -m mbse_runtime --ide HOST:PORT [--reuse]", file=sys.stderr)
            raise SystemExit(2)
        from mbse_runtime import warm

        warm.main(address, reuse="--reuse" in rest)
        return
    if not args or args[0].startswith("-"):
        print(USAGE, file=sys.stderr)
        raise SystemExit(2)
    cli.main(args[0], args[1:])


if __name__ == "__main__":
    main()
