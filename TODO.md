# TODO

Known issues that are not fixed yet, found while making the project ruff-clean
(December 2026). Notebook cells are given by cell ID, as cell numbers shift.

## Notebooks

- [ ] **`covidat-old`: Upper Austrian times are 1 hour (winter) or 2 hours
      (summer) late.** `extractlk` writes Vienna local time without an offset, but
      cells `7dee00fd` (`Datum`) and `adeccba5` (`pubdate`) read it as UTC through
      `cov.parseutc_at`. The calendar day is never wrong, as the latest time is
      20:00. Fix: parse without `utc=True`, then `tz_localize("Europe/Vienna")`.
- [ ] **`covidat-old`: `melt` fails with the current pandas** (2.3.3) in cell
      `53527a78`: "`var_name` must be a scalar". The next code cell fails as a
      result. Fix (tested): name the column levels with
      `hdr.set_names(["Bundesland", "percentile"])` and drop the `var_name`
      argument.
- [ ] **`covidat-old`: calls without a required argument.** Only reached with
      `DISPLAY_SHORTRANGE_DIAGS = True`. `logview` is missing for `cov.plt_mdiff` in
      cells `31f60ff6`, `b2a8bdbc` and `786e061a` (4 calls), `sharey` for
      `cov.plt_mdiff1` in cell `0c646663`.

## Running `covidat-old` again

The notebook expects unpacked input files, but covidat-data only has archives
by now. With the data below in place (except for the full AGES history), 33 cells
failed. 7 of those were due to a crash in `extractlk` that is fixed now, 2 to `melt`
(see above).

Paths are relative to `COVAT_COLLECT_ROOT`, archives to `data/covid` in covidat-data:

| Needed | Source |
|---|---|
| `covid/ages_all/20230630/*_orig_csv_ages.zip` | `ages_last.zip`, renamed to match |
| `covid/ages_all/<YYYYMMDD>/…` for all earlier days | [`data_ages_all` release](https://github.com/zeitferne/covidat-data/releases/tag/data_ages_all), 12 GB unpacked |
| `covid/extractlk.csv`, `covid/extractlk.dead.csv` | Run `python -m covidat.extractlk <dir>` in `covid/`, with `<dir>` from `ooe-landeskorrespondenz-cov-situation.tar.xz` |
| `covid/wien/wien.csv` | `collectwien` with the files from `wien-kennzahlen.tar.xz`, see below |

- [ ] **Check the remaining 24 failing cells with the full AGES history.** They
      probably fail only because a single day of data was available, but this is
      not confirmed.
- [ ] **`collectwien` does not match the archive or the notebook:**
  - It only reads files directly in its input directory, while the archive has one
    subdirectory per year.
  - It writes `wien/wien.csv`, while the notebook reads `covid/wien/wien.csv`.
  - It stops at `2022/kennz_wien_20220101_000000.htm`, as the text does not match
    the expected pattern. Only the 2023 files were tested successfully.

`Sterbetafeln` needs `Jaehrliche_Sterbetafeln_1947_bis_2022_fuer_Oesterreich.ods` in
`COVAT_COLLECT_ROOT`. The file is in neither repository, so the notebook could not be
tested beyond cell `6555f70e`, which loads it.
