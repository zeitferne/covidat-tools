# Legacy TODO

Known issues in legacy code, which are not planned to be fixed. See [TODO.md](TODO.md)
for the others.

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
