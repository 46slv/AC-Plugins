# Provenance

This umbrella repository is a fresh snapshot of four component repositories.
Source commits (component directory in this repository -> source repository -> commit):

| Component directory | Source repository | Source commit |
| --- | --- | --- |
| `animecomp-suite/` | AnimeComp-Suite | `4680d60` |
| `distance-gradation/` | DistanceGradation-ofx | `33916e1` |
| `celrestore/` | CelRestore-ofx | `a8f3427` |
| `ac-colorkey-smoother/` | AC-ColorKey-Smoother-ofx | `f2317b1` |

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
files. No internal paths, task numbers, or internal tool names remain. Public plugin IDs
(`com.46slv.*`), bundle names, labels, and group names are unchanged.
