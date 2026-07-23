"""
Single test entrypoint for the AAVAIL capstone.

Uses Python's standard unittest discovery so the suite can run even before
optional developer tools such as pytest are installed.
"""

import sys
import unittest


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
