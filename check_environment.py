"""Check that Python and the required libraries are installed.

Run from the repo root:  python check_environment.py
"""
import importlib
import sys

REQUIRED = ["pandas", "numpy", "scipy", "statsmodels", "matplotlib", "openpyxl", "pyarrow"]


def main() -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 10):
        print("  ! Python 3.10 or newer is recommended")
        ok = False

    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            print(f"  OK  {name} {getattr(module, '__version__', '')}")
        except ImportError:
            print(f"  MISSING  {name}  ->  pip install {name}")
            ok = False

    print("\nAll good." if ok else "\nFix the items above, then run this again.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
