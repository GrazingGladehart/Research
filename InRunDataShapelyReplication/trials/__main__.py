# trials/__main__.py
from pathlib import Path
import subprocess
import sys

for script in sorted(Path(__file__).parent.glob("*.py")):
    if script.name == "__init__.py" or script.name == "__main__.py":
        continue

    module = f"trials.{script.stem}"
    result = subprocess.run([sys.executable, "-m", module])

    if result.returncode != 0:
        raise SystemExit(result.returncode)