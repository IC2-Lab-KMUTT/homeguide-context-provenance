"""Start the HomeGuide web app from any working directory:  python path/to/homeguide-context-poisoning/run_server.py [--port 8000]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from homeguide.server import main  # noqa: E402

if __name__ == "__main__":
    main()
