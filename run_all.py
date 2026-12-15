"""Shim so the protocol runs as `python run_all.py --seeds 5` from the project root."""
from rlgl.run_all import main

if __name__ == "__main__":
    main()
