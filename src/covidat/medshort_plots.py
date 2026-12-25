"""Plots and tables of medicine shortages, see `medshort` for the data."""

from datetime import date, timedelta

import matplotlib.dates
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from matplotlib.axes import Axes
from matplotlib.container import BarContainer

from . import cov
from .medshort import ShortageList


def label_avail(avail: str) -> str:
    return avail.replace("verfügbar gemäß §4 (1)", "§4(1) (~Mangel entgegen Herstellerangabe)").replace(
        "teilweise verfügbar", "gewisse Größen voll verfügbar (Verwechslung mit eing. verf. möglich)"
    )


def _stamp(dt: date) -> str:
    return dt.strftime("Stand %d.%m.%y")


def _longstamp(dt: date) -> str:
    return "Darstellung: @zeitferne | Daten: medicineshortage.basg.gv.at/vertriebseinschraenkungen, " + _stamp(dt)


def _decorate_counts(ax: Axes, counts: pd.DataFrame, *, titley: float, supy: float) -> None:
    ax.figure.suptitle("Medikamentenmangel in Österreich", y=supy)
    cov.set_date_opts(ax, showyear=True)
    ax.axvline(
        matplotlib.dates.date2num(pd.Timestamp("2023-06-23T12:00:00")),
        color="k",
        ls=":",
        label="Umstellung eigener Datensammlung von xlsx auf xml",
    )
    ax.set_title(_longstamp(counts.iloc[-1]["Datum"]), y=titley)
    ax.set_ylabel("Anzahl Human-Medikamente")
    ax.figure.autofmt_xdate()


def plt_counts_stacked(counts: pd.DataFrame) -> None:
    # ax = sns.area(counts, x="Datum", y="N", hue="Availability", marker="o")
    # ax = counts.pivot(index="Datum", columns="Availability", values="N").resample("D").plot.bar(stacked=True)
    # cov.set_date_opts(ax)
    # ax.set_ylim(bottom=0)
    _fig, ax = plt.subplots()
    ax.set_axisbelow(False)
    # ax.plot(medshort["NLimitedMeds"], marker="o", color="grey",
    #        label="Anzahl Einträge insgesamt, inkl. Veterinär: " + str(medshort["NLimitedMeds"].iloc[-1]), zorder=1)
    pltr = cov.StackBarPlotter(
        ax, pd.date_range(start=counts["Datum"].min(), end=counts["Datum"].max(), freq="1D"), lw=0, width=1
    )
    ax.set_prop_cycle(color=sns.color_palette("plasma", n_colors=counts["Availability"].nunique()))
    for avail, avail_d in counts.groupby("Availability", sort=False, observed=False):
        # display(avail_d)
        pltr(
            avail_d.set_index("Datum")["N"].resample("1D").interpolate(limit=1).to_numpy(),
            label=label_avail(str(avail)) + ": " + str(avail_d["N"].iloc[-1]),
        )
    # ax.figure.autofmt_xdate()
    _decorate_counts(ax, counts, titley=1.05, supy=1.01)
    ax.legend(loc="lower left", title="Anzahl Human-Medikamente je Kategorie")


def plt_counts_lines(counts: pd.DataFrame) -> None:
    pdata = counts.copy()
    pdata["Availability"] = pdata["Availability"].astype(str).map(label_avail)
    fig, ax = plt.subplots()
    sns.lineplot(pdata, x="Datum", y="N", hue="Availability", palette="plasma_r", ax=ax)
    # Replaced by the sorted one below
    if legend := ax.get_legend():
        legend.remove()
    _decorate_counts(ax, counts, titley=1.14, supy=1.065)
    fig.legend(
        *cov.sortedlabels(ax, pdata, "N", "Availability", fmtval=lambda v: f"{v:.0f}"),
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
    )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("")
    fig.autofmt_xdate()


def _plt_resupply_ax(lst: ShortageList, ax: Axes, centerdate: pd.Timestamp) -> None:
    sx = lst.data
    tod = sx["Datum_letzte_Aenderung"].max()

    ax.set_title(_stamp(lst.date))
    ax.set_ylabel("Anzahl versch. Medikamente")
    pdata = sx[
        sx["Datum_voraussichtliche_Wiederbelieferung"].between(centerdate - timedelta(60), centerdate + timedelta(200))
    ]
    # sx0 = sx.assign(
    #     Datum_voraussichtliche_Wiederbelieferung_n=matplotlib.dates.date2num(
    #         sx["Datum_voraussichtliche_Wiederbelieferung"]
    #     )
    # )
    sns.histplot(
        pdata,
        x="Datum_voraussichtliche_Wiederbelieferung",
        hue="Status",
        multiple="stack",
        binwidth=7,
        palette="plasma_r",
        ax=ax,
    )
    # cov.set_date_opts(ax, showyear=True)
    # ax.tick_params(rotation=90)
    ax.axvline(tod, color="k", ls="--")


def plt_resupply(cur: ShortageList, old: ShortageList) -> None:
    fig, axs = plt.subplots(nrows=2, sharex=True, sharey=True)
    fig.suptitle("Voraussichtliche Medikamenten-Wiederbelieferungen je Kalenderwoche", y=0.95)
    centerdate = cur.data["Datum_letzte_Aenderung"].max()
    _plt_resupply_ax(cur, axs[0], centerdate)
    _plt_resupply_ax(old, axs[1], centerdate)
    axs[1].set_xlabel("Kalenderwoche der vorraussichtlichen Wiederbelieferung")
    axs[1].get_legend().remove()
    cov.set_date_opts(axs[1])
    cov.stampit(fig, "BASG")


def display_changes(cur: ShortageList, old: ShortageList) -> None:
    # See git history (9bf30f935c07cc6ea290dfb0776bb3b656737007) for extended table display
    cols = ["Status"]
    sxcmp = cur.data.set_index("Name")[cols].join(old.data.set_index("Name")[cols], rsuffix=" vorher", how="outer")
    sxcmp = sxcmp.loc[sxcmp["Status"] != sxcmp["Status vorher"]]
    # sx.set_index("Name")[cols].compare(sx_old.set_index("Name")[cols], keep_equal=True)

    rm_mask = pd.isna(sxcmp["Status"])
    sxrm = sxcmp[rm_mask]
    new_mask = pd.isna(sxcmp["Status vorher"])
    sxnew = sxcmp[new_mask]
    sxchg_mask = ~new_mask & ~rm_mask
    sxchg = sxcmp[sxchg_mask]

    display(
        Markdown(
            f"{len(sxcmp)} insgesamt mit geändertem Status im Vergleich "
            f"{_stamp(old.date)} (vorher) mit {_stamp(cur.date)} (aktuell), davon:\n"
            f"\n* {len(sxrm)} von Mangelliste entfernt "
            "(d.h. wieder uneingeschränkt verfügbar oder ggf. dauerhaft aus Register gestrichen): "
            + ", ".join(
                f"‒{v} {k}" for k, v in sxrm["Status vorher"].value_counts().pipe(lambda s: s[s > 0]).to_dict().items()
            )
            + f"\n* {len(sxnew)} neu auf Mangelliste gekommen: "
            + ", ".join(
                f"+{v} {k}" for k, v in sxnew["Status"].value_counts().pipe(lambda s: s[s > 0]).to_dict().items()
            )
            + f"\n* die restlichen {len(sxchg)} mit geänderter Verfügbarkeit:"
        )
    )
    display(
        sxchg.reset_index()
        .groupby(["Status vorher", "Status"], observed=True)
        .count()
        .query("Name > 0")
        .rename(columns={"Name": "Anzahl"})
    )


def plt_reasons(lst: ShortageList) -> None:
    # fig, axs = plt.subplots(ncols=2, sharey=True, gridspec_kw={'width_ratios':[2,1])
    fig, ax = plt.subplots(figsize=(5, 5))
    pdata = lst.data.query("Status not in ('verfügbar',)").copy()
    pdata.fillna({"Grund": "?"}, inplace=True)
    # ax = sx0.value_counts("Grund", ascending=True, dropna=False).plot.barh()
    top = pdata.value_counts("Grund")
    pdata = pdata.sort_values(by="Grund", key=lambda ks: ks.map(top.index.get_loc))
    sns.histplot(
        pdata,
        y="Grund",
        hue="Status",
        multiple="stack",
        # dodge=False,
        stat="count",
        discrete=True,
        palette="plasma_r",
        ax=ax,
    )
    # ax.bar_label(ax.containers[0])
    fig.suptitle("Ans BASG gemeldeter Grund für Mangel (alle Verfügbarkeits-Kategorien)", y=0.96, x=0)
    ax.set_title(_longstamp(lst.date), x=0)

    # ax = sx.query("Status == 'nicht verfügbar'").value_counts("Grund", ascending=True).plot.barh(ax=axs[1])
    # ax.bar_label(ax.containers[0])
    ax.set_xlabel("Anzahl verschiedener Medikamente")


def plt_unavailable_reasons(lst: ShortageList) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    reasons = lst.data.query("Status == 'nicht verfügbar'").value_counts("Grund", ascending=True, dropna=False)
    reasons.plot.barh(ax=ax)
    bars = ax.containers[0]
    assert isinstance(bars, BarContainer)
    ax.bar_label(bars)
    fig.suptitle('Ans BASG gemeldeter Grund für Mangel (nur "nicht verfügbar")', y=0.96, x=0)
    ax.set_title(_longstamp(lst.date), x=0)
    ax.set_xlabel("Anzahl verschiedener Medikamente")


def _top_ingredients(data: pd.DataFrame, min_count: int) -> pd.DataFrame:
    """Keep only ingredients with at least `min_count` entries, most frequent first. Expects one per row."""
    top = data.value_counts("Wirkstoffe", dropna=False).where(lambda x: x >= min_count).dropna().index
    data = data.loc[data["Wirkstoffe"].isin(top)]
    return data.sort_values(by="Wirkstoffe", key=lambda ks: ks.map(top.get_loc))


def plt_ingredients(lst: ShortageList) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    anz = 5
    pdata = _top_ingredients(lst.data.explode("Wirkstoffe"), anz)
    sns.histplot(
        pdata,
        y="Wirkstoffe",
        discrete=True,
        stat="count",
        hue="Status",
        multiple="stack",
        palette="plasma_r",
        ax=ax,
    )
    fig.suptitle(f"Mangel-Medikamente je Wirkstoff (Mehrfachzählung bei mehreren) und Status (nur Anzahl >= {anz})")
    ax.set_xlabel("Anzahl verschiedener Medikamente (Mehrfachzählung bei mehreren)")
    loc = matplotlib.ticker.AutoLocator()
    loc.set_params(integer=True)
    ax.xaxis.set_major_locator(loc)
    sns.move_legend(
        ax,
        "lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=5,
        title=None,
        frameon=False,
    )
    ax.set_title(_longstamp(lst.date), y=1.05)


GRUND_DEFINITION = (
    (
        "Markt",
        (
            "Vorübergehende Einstellung des Inverkehrbringens",
            "Regulatorische Änderungen",
            "Produktionstransfer zu einem alternativen Hersteller",
            "Wechsel des Zulassungsinhabers",
            "Versorgungspriorisierung anderer Länder",
            "Änderung der Packungsgröße",
            "Konkursverfahren des Herstellers oder des Zulassungsinhabers",
        ),
    ),
    (
        "Verknappung des Wirkstoffes",
        ("Verknappung des Wirkstoffes",),
    ),  # Könnte Kapzität, Markt oder Verzögerung beim WS sein
    (
        "Kapazitätsprobleme",
        (
            "Kapazitätsengpässe bei der Herstellung",
            "Erhöhter Mehrbedarf",
        ),
    ),
    (
        "Verzögerung",
        (
            "Verzögerung bei der Auslieferung",
            "Verzögerung bei der Herstellung",
            "Verzögerung in der Packmittelbeschaffung",
        ),
    ),
    (
        "Qualitätsprobleme & Sonstiges",
        (
            "Qualitätsprobleme des Fertigproduktes",
            "Rückruf von Chargen am Markt",
            "Qualitätsprobleme der Bulkware",
            "Verzögerung in der Freigabe des Fertigproduktes",
            "Auslieferungsstopp aufgrund eines Qualitätsmangels",
            "GMP-Inspektionsverfahren für den Hersteller noch nicht abgeschlossen",
            "Hersteller nicht GMP-konform",
            "Qualitätsprobleme bei der Herstellung",
            "Untersuchungen beim Hersteller aufgrund von GMP-Problemen",
            "Verzögerung in der Auslieferung aufgrund der Umsetzung der Fälschungsrichtlinie",
            "Sonstiger",
        ),
    ),
    # ("Sonstiger", ('Sonstiger',)),
)

GRUND_MAP = {g: k for (k, gs) in GRUND_DEFINITION for g in gs}


def plt_ingredient_reasons(lst: ShortageList) -> None:
    display("Grundkategorien:", GRUND_DEFINITION)

    query = "Status not in('teilweise verfügbar', 'verfügbar')"
    pdata = lst.data.query(query).explode("Wirkstoffe")
    pdata["Grund"] = pdata["Grund"].replace(GRUND_MAP)
    anz = 5
    pdata = _top_ingredients(pdata, anz)
    fig, ax = plt.subplots(layout="constrained")
    sns.histplot(
        pdata,
        y="Wirkstoffe",
        hue="Grund",
        multiple="stack",
        # dodge=False,
        stat="count",
        discrete=True,
        ax=ax,
    )
    loc = matplotlib.ticker.AutoLocator()
    loc.set_params(integer=True)
    ax.xaxis.set_major_locator(loc)

    sns.move_legend(
        ax,
        "lower center",
        bbox_to_anchor=(0.5, 1.1),
        ncol=5,
        title=None,
        frameon=False,
    )
    fig.suptitle(
        f"Mangel-Medikamente je Wirkstoff (Mehrfachzählung bei mehreren) und Grund (nur Anzahl >= {anz})",
        # y=1.02
    )
    ax.set_title(
        _longstamp(lst.date) + "\nArzneimittelspezialitäten, auf der Vertriebseinschränkungs-Liste des BASG, "
        "bei denen keine Packung voll verfügbar ist",
        # y=1.06,
    )
    ax.set_xlabel("Anzahl verschiedener Medikamente (Mehrfachzählung bei mehreren) ")
