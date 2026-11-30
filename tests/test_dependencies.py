import subprocess
import sys


def test_engine_does_not_import_transformers():
    """The reference is for tests only. A fresh interpreter, because the tests themselves import it."""
    program = (
        "import pkgutil, sys, importlib, scratchference\n"
        "for module in pkgutil.walk_packages(scratchference.__path__, 'scratchference.'):\n"
        "    importlib.import_module(module.name)\n"
        "assert 'transformers' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", program], check=True)
