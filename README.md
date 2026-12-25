# covidat-tools

> Fix-fertige Auswertungen stehen zur Verfügung:
>
> * 📊 [monitoring](https://zeitferne.github.io/covidat-tools/export/monitoring.html):
>   Medikamentenmangel, SARI-Krankenhausaufnahmen, Krankenstände, Sterbefälle, Influenza.
>   Wird i.d.R. [täglich aktualisiert](.github/workflows/update-data.yaml) (ca. 6 Uhr morgens).
> * [covidat-old](https://zeitferne.github.io/covidat-tools/export/covidat-old.html):
>   Auswertungen zu COVID-19 aus den eingestellten EMS-Daten. Wird nicht mehr aktualisiert
>   ([letzte Version des Notebooks](https://github.com/zeitferne/covidat-tools/blob/28494091bda8448d634d9245caea18160b1f2612/notebooks/covidat-old.ipynb)).
> * [Sterbetafeln](https://zeitferne.github.io/covidat-tools/export/Sterbetafeln.html):
>   Darstellungen von Lebenserwartungen & Veränderungen im Zeitverlauf.
>   Wird nicht mehr aktualisiert
>   ([letzte Version des Notebooks](https://github.com/zeitferne/covidat-tools/blob/28494091bda8448d634d9245caea18160b1f2612/notebooks/Sterbetafeln.ipynb)).

Tooling (Python scripts) and Jupyter/IPython notebooks for use with
[covidat-data](https://github.com/zeitferne/covidat-data).

This project uses [uv](https://docs.astral.sh/uv/) for packaging & dependency
management. `uv sync` installs everything into `.venv`.
Python 3.14 has to be installed already, uv does not download it automatically. If you
do not have it, run `uv python install` first.

Refer to the daily update
[GitHub action workflow definition](.github/workflows/update-data.yaml)
for how to update & prepare the data. Use `make serve` to work interactively with
the notebooks & edit them, (instead of the `python -m covidat.export` that the
workflow uses).

### Dev container

[`.devcontainer`](.devcontainer/devcontainer.json) provides an environment with
all dependencies, uv and the `de_AT.UTF-8` locale that the notebooks need. It
expects covidat-data to be cloned next to this repository and mounts it
(writable) in the same relative location:

```
some-directory/
├── covidat-data/
└── covidat-tools/
```

`COVAT_DATA_ROOT` and `COVAT_COLLECT_ROOT` are already set. You can also open the
notebooks directly in VS Code, using `.venv` as kernel. Generate the data they
need first:

```bash
uv run collectshortage
uv run collectsvat
```

## Interesting scripts

These might be the most interesting ones as they work directly with the data and
can also be useful if you plan to use R, Excel, etc. to analyze the data:

* [**dldata:**](src/covidat/dldata.py) This script is run on a daily schedule to collect files for
  covidat-data. Think twice if you really need to have your own duplicate of
  this job (but yes, theoretically I might miss some files, even though I do
  have a somewhat redundant setup with a cron job on a virtual server as well as
  local executions). You'll need to give the script an email address that it
  will send to all URLs it requests so that you can be contacted in case of
  troubles. The config used for covidat-data is in [`dldata.toml`](dldata.toml).

  This script is built to run without any library dependencies, for speedier
  execution of the "no-op" path in GitHub actions.
* [**collectshortage:**](src/covidat/collectshortage.py) Summarizes collected basg-medicineshortage data into a
  single csv (count of limited products per day, usage (human/animal), and type
  of limitation)

These scripts read these environment variables (via [`util.py`](src/covidat/util.py)):

* `COVAT_DATA_ROOT`: Root directory for persistent data (dldata target,
  other's source). Directory should already exist (may be empty).
* `COVAT_COLLECT_ROOT`: Root directory for writing generated data to.
  Directory should already exist (may be empty).


Of historical interest is also
[`cmpdead.py`](https://github.com/zeitferne/covidat-tools/blob/28494091bda8448d634d9245caea18160b1f2612/src/covidat/cmpdead.py)
which was used to generate & post the tweets of <https://twitter.com/covidatTicker>. It was
removed in a cleanup in December 2026, together with other code that is not used anymore, e.g.
for wastewater monitoring, EuroMOMO z-scores and downloads that do not exist anymore. See the
[last commit before the cleanup](https://github.com/zeitferne/covidat-tools/tree/54e49a6fbda1d09c1fed83326e435fde2aa26b1a)
for all of it.
