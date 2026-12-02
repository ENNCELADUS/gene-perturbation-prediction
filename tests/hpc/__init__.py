import importlib.util
import sys
from pathlib import Path
from types import ModuleType

HPC = Path(__file__).resolve().parents[2] / "hpc"


def load(name: str, path: str) -> ModuleType:
    """Run the harness script hpc/<path> (a plain file, not a package) as module
    ``name``, registered in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, HPC / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
