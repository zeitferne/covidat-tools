# Legacy TODO

Known issues in legacy code, found in December 2026 and not planned to be fixed.
See [TODO.md](TODO.md) for the others. Notebook cells are given by cell ID, as cell
numbers shift.

## `covidat-old`

The notebook expects unpacked input files, but covidat-data only has archives
by now. With the data below in place (except for the full AGES history), 33 cells
failed. 7 of those were due to a crash in `extractlk` and 2 to `melt`, both fixed now.

Paths are relative to `COVAT_COLLECT_ROOT`, archives to `data/covid` in covidat-data:

| Needed | Source |
|---|---|
| `covid/ages_all/20230630/*_orig_csv_ages.zip` | `ages_last.zip`, renamed to match |
| `covid/ages_all/<YYYYMMDD>/…` for all earlier days | [`data_ages_all` release](https://github.com/zeitferne/covidat-data/releases/tag/data_ages_all), 12 GB unpacked |
| `covid/extractlk.csv`, `covid/extractlk.dead.csv` | Run `python -m covidat.extractlk <dir>` in `covid/`, with `<dir>` from `ooe-landeskorrespondenz-cov-situation.tar.xz` |
| `covid/wien/wien.csv` | `collectwien` with the files from `wien-kennzahlen.tar.xz`, see [below](#collectwien) |

- [ ] **Check the remaining 24 failing cells with the full AGES history.** They
      probably fail only because a single day of data was available, but this is
      not confirmed.

- [ ] **Missing input file:** `cov.bezname_to_kfz` reads `kennzeichen_at.csv` from the
      working directory, but the file is in neither repository. Cell `4c1efe6e` uses
      the function to label plots by `Bezirk`.

## `collectwien`

- [ ] **`collectwien` does not match the archive or the notebook:**
  - It only reads files directly in its input directory, while the archive has one
    subdirectory per year.
  - It writes `wien/wien.csv`, while the notebook reads `covid/wien/wien.csv`.
  - It stops at `2022/kennz_wien_20220101_000000.htm`, as the text does not match
    the expected pattern. Only the 2023 files were tested successfully.

## `Sterbetafeln`

- [ ] **Missing input file:** the notebook needs
      `Jaehrliche_Sterbetafeln_1947_bis_2022_fuer_Oesterreich.ods` in
      `COVAT_COLLECT_ROOT`. The file is in neither repository, so the notebook could
      not be tested beyond cell `6555f70e`, which loads it.
