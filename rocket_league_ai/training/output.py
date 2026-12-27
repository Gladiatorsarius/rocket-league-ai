"""Where the learning library's own printing goes.

The library prints progress from its build, load, save and learn calls. A
training worker's stdout carries protocol lines, so anything else written there
would be read as a malformed message: everything the library says goes to stderr.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator


@contextlib.contextmanager
def library_output_on_stderr() -> Iterator[None]:
    """Send the library's own printing to stderr while it works."""
    with contextlib.redirect_stdout(sys.stderr):
        yield
