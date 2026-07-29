# Minimal vendored NIPA source

This directory contains only the DeepRobust files required by the NIPA
node-injection experiment. The source is pinned to commit
`92ad433645fef68c8e3d74458451842323809bf6`.

Unused attacks, defense baselines, examples, datasets, and documentation from
the upstream repository are excluded. Package `__init__.py` files are narrowed
to the retained modules; the NIPA algorithm files themselves are unchanged.
The upstream MIT license is retained in `LICENSE`.
