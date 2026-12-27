"""Where the learning library's own printing goes.

The library prints progress from its build, load, save and learn calls, and part
of it comes from a C++ extension that writes to file descriptor 1 directly. A
training worker's stdout carries protocol lines, so anything else written there
would be read as a malformed message: everything the library says goes to stderr,
both the Python printing and the descriptor the extension writes to.
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator


@contextlib.contextmanager
def library_output_on_stderr() -> Iterator[None]:
    """Send the library's own printing, including a C++ extension's, to stderr."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved, 1)
        os.close(saved)
