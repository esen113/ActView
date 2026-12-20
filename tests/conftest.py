"""Keep collection-time dependency stubs from leaking across test modules."""

# Several legacy unit tests install lightweight stubs only when these required
# runtime dependencies have not been imported yet. Pytest collects all test
# modules in one interpreter, so a stub created by an early module can otherwise
# break a later module that imports the real package.
import networkx  # noqa: F401
import numpy  # noqa: F401
import pandas  # noqa: F401
