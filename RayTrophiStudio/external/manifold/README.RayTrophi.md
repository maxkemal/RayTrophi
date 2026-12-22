Manifold 4.0.0 (https://github.com/elalish/manifold, tag v4.0.0, commit 2800e3b4), Apache-2.0,
unmodified sources. `include/manifold/version.h` is the file CMake generates from version.h.in.

Studio only: `ModelGen` uses it for mesh booleans. Built serially (`MANIFOLD_PAR=-1`) so equal
input gives equal output. CrossSection, the 2D boolean engine and the bindings are not included.
