# Release process

1. Update `pyproject.toml` version and dependency lock intentionally.
2. Run format, lint, mypy, tests, staging simulation, failure scenarios, package build, and Docker build.
3. Review ADR/data/model documentation and benchmark claims. New results require raw data and metadata.
4. Commit a clean tree and create signed tag `vX.Y.Z` matching the project version.
5. The release workflow reruns checks, builds wheel/sdist, creates SHA-256 sums, and uploads immutable
   workflow artifacts. It does not publish automatically.
6. A human reviews evidence before publishing a package/image or approving a production deployment.

`python scripts/release_check.py --tag v0.1.0` performs the local version/check/build step. Container
base tags are not digest-pinned in this reference, so fully bit-for-bit container reproducibility is
a known gap rather than a claimed property.

