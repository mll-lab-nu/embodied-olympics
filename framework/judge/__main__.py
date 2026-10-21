"""python -m framework.judge RUN_DIR ...  (= eo judge; see cli.py)"""
import sys

from .cli import main

sys.exit(main())
