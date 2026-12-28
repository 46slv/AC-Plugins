# Provenance

This umbrella repository is a fresh snapshot of four component repositories.
Source commits (component directory in this repository -> source repository -> commit):

| Component directory | Source repository | Source commit |
| --- | --- | --- |
| `animecomp-suite/` | AnimeComp-Suite | `8b4fc44` |
| `distance-gradation/` | DistanceGradation-ofx | `f81da02` |
| `celrestore/` | CelRestore-ofx | `b88bebf` |
| `ac-colorkey-smoother/` | AC-ColorKey-Smoother-ofx | `88c2bb8` |

## Snapshot method

For each source repository, only tracked files (`git ls-files`) were copied into the
corresponding component directory, preserving relative paths. Untracked files,
build outputs, and caches were not copied. File counts match the source tracked
counts: 115 / 13 / 15 / 17.

No git history was imported. This avoids carrying internal commit messages, paths,
and identifiers (and any secrets) from history, gives the public repository a clean
initial commit, and leaves the original repositories and their history untouched.

## Sanitization

Internal development paths, task identifiers, and internal process labels were removed
or replaced with component-relative references and public descriptions in the copied
files. No internal paths, task numbers, or internal tool names remain.

The AC rename changed plugin IDs (`com.46slv.*` suffixes under `com.46slv.ac.*`),
bundle names, OFX groups, Fuse class IDs, and Fuse categories to the AC naming
convention, while repository/component directory names and internal C++ namespaces
and library names remain unchanged in the source repositories.
