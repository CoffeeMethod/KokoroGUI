import sys

from . import ticket
from .errors import EXIT_INTERRUPTED


def _main() -> int:
    # Before `cli`, whose imports take seconds: `stop` has to find a detached player from the start.
    if ticket.claim_from_env() is False:
        return EXIT_INTERRUPTED
    from .cli import main

    try:
        return main()
    finally:
        if ticket.mine is not None:
            ticket.mine.release()


if __name__ == "__main__":
    sys.exit(_main())
