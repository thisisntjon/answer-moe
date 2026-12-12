"""Enable `python -m answer_moe ...` invocation."""

import sys

from answer_moe.router.cli import main

if __name__ == "__main__":
    sys.exit(main())
