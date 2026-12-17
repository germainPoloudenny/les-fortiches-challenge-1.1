"""Open the local browser interface or run a command-line pipeline."""

import sys

if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] in ("--web", "--gui", "--no-browser"):
        from src.web.server import main

        main(sys.argv[2:] if sys.argv[1:2] in (["--web"], ["--gui"]) else sys.argv[1:])
    elif sys.argv[1] == "--compare":
        from src.benchmark.evaluate import main

        main()
    else:
        from src.pipelines.runner import main

        main()
