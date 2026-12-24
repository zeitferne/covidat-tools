# TODO

Known issues that are not fixed yet, found while making the project ruff-clean
(December 2026). Notebook cells are given by cell ID, as cell numbers shift.
Issues in legacy code are in [legacy-todo.md](legacy-todo.md).

## Running `covidat-old` again

The notebook expects unpacked input files, but covidat-data only has archives
by now. With the data below in place (except for the full AGES history), 33 cells
failed. 7 of those were due to a crash in `extractlk` and 2 to `melt`, both fixed now.

Paths are relative to `COVAT_COLLECT_ROOT`, archives to `data/covid` in covidat-data:

| Needed | Source |
|---|---|
| `covid/ages_all/20230630/*_orig_csv_ages.zip` | `ages_last.zip`, renamed to match |
| `covid/ages_all/<YYYYMMDD>/…` for all earlier days | [`data_ages_all` release](https://github.com/zeitferne/covidat-data/releases/tag/data_ages_all), 12 GB unpacked |
| `covid/extractlk.csv`, `covid/extractlk.dead.csv` | Run `python -m covidat.extractlk <dir>` in `covid/`, with `<dir>` from `ooe-landeskorrespondenz-cov-situation.tar.xz` |
| `covid/wien/wien.csv` | `collectwien` with the files from `wien-kennzahlen.tar.xz`, see [legacy-todo.md](legacy-todo.md) |

- [ ] **Check the remaining 24 failing cells with the full AGES history.** They
      probably fail only because a single day of data was available, but this is
      not confirmed.
