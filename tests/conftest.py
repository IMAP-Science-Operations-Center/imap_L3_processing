"""Give every pytest process its own SpacePy configuration directory.

SpacePy 0.7.0 rewrites ``$SPACEPY/.spacepy/spacepy.rc`` (default ``~/.spacepy``) on every
``import spacepy`` without any locking, and its own rewrite drops the ``[spacepy]`` section
header, so every import truncates and regenerates the file. When pytest-xdist workers import
SpacePy at the same moment, one can read another's half-written file and crash with
``UnboundLocalError: cannot access local variable 'nextsec'``, which aborts test collection.

Pointing ``SPACEPY`` at a fresh temporary directory per process means no two processes ever
share that file. This must happen at module import time, before any test module imports
SpacePy, and once per process: xdist workers inherit the controller's environment, so a single
session-wide directory would still be shared. Each directory is removed when its process exits.
Runs through ``python -m unittest`` do not load this file and keep using ``~/.spacepy``, which is
safe because they run in a single process.
"""

import atexit
import os
import shutil
import tempfile

_spacepy_config_parent = tempfile.mkdtemp(prefix="imap_l3_spacepy_")
os.environ["SPACEPY"] = _spacepy_config_parent
atexit.register(shutil.rmtree, _spacepy_config_parent, ignore_errors=True)
