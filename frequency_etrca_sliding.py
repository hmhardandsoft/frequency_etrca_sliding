"""Four-target sliding-window eTRCA experiment entry point."""
import multiprocessing as mp
from online_experiment import main

if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
