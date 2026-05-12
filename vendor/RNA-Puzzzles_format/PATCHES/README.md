# Patches applied to RNA-Puzzzles_format

This directory documents local modifications applied to the cloned upstream
`RNA-Puzzles/RNA-Puzzzles_format` repository (cf. parent `.git/` for upstream
remote).

## Why patches are needed

The upstream is from 2013/2016 and contains Python 2 syntax (e.g. `print stmt`,
`xrange`, `file()` builtin) that no longer parses on Python 3.10+. CASP17
proper functioning requires running these tools under Python 3 (Biopython
on PyPI no longer ships Py2 wheels).

Additionally, `rna_puzzles_format.py` contains a long-standing bug where the
`N4` atom of cytosine has its element column set to `O` (oxygen) instead of
`N` (nitrogen). This affects only the format / serialization of zero-coord
template PDBs, not chemistry, but it cascades into `format_check.py` failures
when downstream tools strictly verify element columns.

## Files

| Patch | Scope | Origin |
|---|---|---|
| `001-py3-compat.patch` | Python 2 → 3 syntax (print, xrange, file) for both `format_check.py` and `rna_puzzles_format.py` | Equivalent fixes were already present in `/039/casp17-aypy-server/vendor/RNA-Puzzzles_format/` (前任 CC 作業) — verified line-by-line |
| `002-rna_puzzles_format-N4-element-bugfix.patch` | Element column for `N4` atom of cytosine: `O` → `N` | Same source as above |

## How to apply (e.g. on a fresh clone)

```bash
cd /rna/exp/040.casp_ens_v2/01/repository/RNA-Puzzzles_format
git apply PATCHES/001-py3-compat.patch
git apply PATCHES/002-rna_puzzles_format-N4-element-bugfix.patch
```

Both patches are independent and do not overlap line-wise; they can be
applied in either order.

## How to revert

```bash
cd /rna/exp/040.casp_ens_v2/01/repository/RNA-Puzzzles_format
git apply -R PATCHES/001-py3-compat.patch
git apply -R PATCHES/002-rna_puzzles_format-N4-element-bugfix.patch
# or simply: git checkout HEAD -- format_check.py rna_puzzles_format.py
```

## How to regenerate (when patches drift)

If the source files are modified and the patches need refreshing:

```bash
cd /rna/exp/040.casp_ens_v2/01/repository/RNA-Puzzzles_format
git diff -- format_check.py > PATCHES/001-py3-compat.patch  # if format_check.py only contains Py3 fixes
# (more careful splitting if N4 fix is also touched)
```

## Verification (reproducible)

Both patches were verified with `git apply --check` against upstream
`origin/master` HEAD `a117bb8` (`Update README.md`, 2024). Round-trip
equivalence confirmed: applying both patches reproduces the exact patched
state used by `/040/01/scripts/format_utils/format_check.py` end-to-end.
