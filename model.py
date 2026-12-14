"""Forecasting around Eid: a holiday that moves ~11 days a year vs calendar-based seasonality.
Simulated apparel retailer with known effects. Run: python model.py"""
import json, os
import numpy as np
import pandas as pd
from slides import Deck, ACCENT, WARN, GOOD, MUTED, FG

OUT = os.path.dirname(os.path.abspath(__file__))
FITR = pd.to_datetime(["2018-06-16", "2019-06-05", "2020-05-24", "2021-05-13",
                       "2022-05-03", "2023-04-22", "2024-04-10", "2025-03-31"])   # approximate, Pakistan
ADHA = pd.to_datetime(["2018-08-22", "2019-08-12", "2020-08-01", "2021-07-21",
                       "2022-07-10", "2023-06-29", "2024-06-17", "2025-06-07"])
DAYS = pd.date_range("2018-01-01", "2025-12-31")
TEST = [2022, 2023, 2024, 2025]
W_F, W_A = (-30, 12), (-10, 3)          # event windows, days relative to Eid
BASE = dict(ramadan=1.15, peak=3.0, closed=0.30, slump=0.75, adha=1.35, noise=0.12, growth=0.08)


def offsets(eids, window):
    """Days relative to that year's Eid, NaN outside the window."""
    off = np.full(len(DAYS), np.nan)
    for e in eids:
        d = (DAYS - e).days.values
        m = (d >= window[0]) & (d <= window[1])
        off[m] = d[m]
    return off


OF, OA = offsets(FITR, W_F), offsets(ADHA, W_A)


def simulate(seed, ramadan, peak, closed, slump, adha, noise, growth):
    rng = np.random.default_rng(seed)
    t = (DAYS - DAYS[0]).days.values / 365.25
    wd = np.array([0.90, 0.90, 0.92, 0.95, 1.00, 1.20, 1.25])[DAYS.day_of_week]
    season = 1 + 0.10 * np.cos(2 * np.pi * (DAYS.day_of_year.values - 350) / 365.25)
    ev = np.ones(len(DAYS))
    ev[(OF >= -30) & (OF <= -11)] = ramadan
    m = (OF >= -10) & (OF <= -1)
    ev[m] = 1.5 + (peak - 1.5) * (OF[m] + 10) / 9          # ramps up to the night before Eid
    ev[(OF >= 0) & (OF <= 2)] = closed
    ev[(OF >= 3) & (OF <= 12)] = slump
    ev[(OA >= -10) & (OA <= -1)] *= adha
    ev[(OA >= 0) & (OA <= 3)] *= 0.5
    return 1000 * (1 + growth) ** t * wd * season * ev * rng.lognormal(0, noise, len(DAYS))


def design(events):
    t = (DAYS - DAYS[0]).days.values / 365.25
    cols = [np.ones(len(DAYS)), t]
    cols += [(DAYS.day_of_week == k).astype(float) for k in range(1, 7)]
    for k in range(1, 11):                                   # yearly seasonality on the Gregorian calendar
        a = 2 * np.pi * k * DAYS.day_of_year.values / 365.25
        cols += [np.sin(a), np.cos(a)]
    if events:
        cols += [(OF == d).astype(float) for d in range(W_F[0], W_F[1] + 1)]
        cols += [(OA == d).astype(float) for d in range(W_A[0], W_A[1] + 1)]
    return np.column_stack(cols)


X_CAL, X_EID = design(False), design(True)


def forecasts(y, year):
    tr = DAYS.year < year
    te = DAYS.year == year
    idx = np.where(te)[0]
    growth = y[DAYS.year == year - 1].sum() / y[DAYS.year == year - 2].sum()
    last_year = y[idx - 364] * growth                        # A: same weekday, 52 weeks ago

    aligned = last_year.copy()                               # C: same day relative to last year's Eid
    for eids, off, win in ((ADHA, OA, W_A), (FITR, OF, W_F)):
        prev = eids[eids.year == year - 1][0]
        for j, i in enumerate(idx):
            if not np.isnan(off[i]):
                aligned[j] = y[DAYS.get_loc(prev + pd.Timedelta(days=int(off[i])))] * growth

    out = {"last_year": last_year, "eid_aligned": aligned}
    for name, X in (("calendar", X_CAL), ("eid_model", X_EID)):
        beta = np.linalg.lstsq(X[tr], np.log(y[tr]), rcond=None)[0]
        resid = np.log(y[tr]) - X[tr] @ beta
        out[name] = np.exp(X[te] @ beta + resid.var() / 2)
    return idx, out


def evaluate(y):
    rows = []
    for year in TEST:
        idx, fc = forecasts(y, year)
        a = y[idx]
        o = OF[idx]
        pre = (o >= -10) & (o <= -1)
        post = (o >= 3) & (o <= 12)
        week = np.arange(len(idx)) // 7
        for name, f in fc.items():
            wa = np.bincount(week, a)[:52]
            wf = np.bincount(week, f)[:52]
            rows.append(dict(model=name, year=year,
                             weekly_wape=np.abs(wf - wa).sum() / wa.sum(),
                             annual_bias=f.sum() / a.sum() - 1,
                             pre_eid=f[pre].sum() / a[pre].sum() - 1,
                             post_eid=f[post].sum() / a[post].sum() - 1,
                             short_units=max(a[pre].sum() - f[pre].sum(), 0),
                             pre_units=a[pre].sum()))
    return pd.DataFrame(rows)


def summarise(df):
    g = df.assign(abs_pre=df.pre_eid.abs(), abs_post=df.post_eid.abs(), abs_bias=df.annual_bias.abs()).groupby("model")
    return g[["weekly_wape", "abs_bias", "pre_eid", "abs_pre", "post_eid", "abs_post"]].mean()


def render(y, R):
    os.makedirs(f"{OUT}/png", exist_ok=True)
    M, rb = R["models"], R["robustness"]
    cal, rule, full, ly = M["calendar"], M["eid_aligned"], M["eid_model"], M["last_year"]
    idx, fc = forecasts(y, 2025)
    eid = FITR[FITR.year == 2025][0]
    d = (DAYS[idx] - eid).days.values
    w = (d >= -40) & (d <= 30)

    def window(name, color, label):
        def plot(ax):
            ax.plot(d[w], y[idx][w], color=FG, lw=3, label="Actual sales")
            ax.plot(d[w], fc[name][w], color=color, lw=3, label=label)
            ax.axvline(0, color=MUTED, ls=":", lw=2)
            ax.set_xlabel("Days from Eid al-Fitr 2025"); ax.set_ylabel("Units per day")
            ax.legend(frameon=False, labelcolor=FG, loc="upper right")
        return plot

    names = ["Same week\nlast year", "Calendar\nmodel", "Lined up\nby Eid", "Model with\nEid days"]
    keys = ["last_year", "calendar", "eid_aligned", "eid_model"]
    cols = [MUTED, WARN, ACCENT, GOOD]

    def bars(col, signed=True, ylabel=""):
        def plot(ax):
            v = [M[k][col] * 100 for k in keys]
            ax.bar(names, v, color=cols)
            span = max(v) - min(min(v), 0)
            for i, x in enumerate(v):
                ax.text(i, x + span * (0.02 if x >= 0 else -0.02), f"{x:+.0f}%" if signed else f"{x:.0f}%",
                        ha="center", va="bottom" if x >= 0 else "top", fontsize=19, color=FG, weight="bold")
            ax.set_ylim(min(min(v), 0) - span * 0.14, max(v) + span * 0.14)
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_ylabel(ylabel); ax.tick_params(axis="x", labelsize=14)
        return plot

    deck = Deck(f"{OUT}/carousel.pdf")
    deck.text("Forecasting, simulated",
              "Right for the year. Half of the Eid rush missed.",
              f"A calendar-based forecast was within {cal['abs_bias']:.1%} of yearly sales, and {abs(cal['pre_eid']):.0%} short "
              "in the 10 days before Eid al-Fitr.",
              big=f"{cal['pre_eid']:.0%}", big_color=WARN)
    deck.text("The setup", "A clothing retailer. Eight years of daily sales.",
              f"Simulated, so the true effects are known: sales build through Ramadan, peak the night before Eid at "
              f"{R['base']['peak']:.0f}x normal, then slump.\n\n"
              f"Each method forecasts a full year ahead using only earlier years, for {TEST[0]} to {TEST[-1]}.\n\n"
              f"Eid moves about {R['eid_shift_days']:.0f} days earlier every year.")
    deck.chart("The usual method", "The calendar model sees a low, wide bump", window("calendar", WARN, "Calendar model"),
               "It learns yearly seasonality from January to December. A peak that lands on a new date each year "
               "gets smeared across several weeks.")
    deck.chart("Before Eid", "Forecast error in the 10 days before Eid", bars("pre_eid", ylabel="Forecast vs actual"),
               f"Average of {len(TEST)} test years. Copying the same week of last year misses too: last year's peak "
               "came about 11 days later.")
    deck.chart("After Eid", "Then it forecasts too much", bars("post_eid", ylabel="Forecast vs actual"),
               f"Days 3 to 12 after Eid. Same week last year forecasts {ly['post_eid']:+.0%}: it places last year's "
               "pre-Eid rush right in this year's slump.")
    deck.chart("Why nobody notices", "The average error looks acceptable", bars("weekly_wape", False, "Average weekly error"),
               f"An average weekly error of {cal['weekly_wape']:.0%} would pass many reviews. Most weeks are ordinary weeks, "
               "so they hide the few that decide the season.")
    deck.chart("The cheap fix", "Line last year up by Eid, not by date", window("eid_aligned", ACCENT, "Lined up by Eid"),
               f"Take last year's sales the same number of days from Eid, then apply growth. A spreadsheet can do it. "
               f"Pre-Eid miss: {rule['abs_pre']:.0%} on average.")
    deck.text("What to take from it", "Tell the forecast where the holiday is.",
              "1. Count days to and from Eid, and use that in place of calendar dates around the holiday.\n\n"
              "2. Score the forecast on the event weeks separately, not only on the yearly average.\n\n"
              f"3. Start with the simple rule. A model with a term for each Eid day did better still "
              f"({full['abs_pre']:.0%} pre-Eid miss, {full['weekly_wape']:.0%} weekly error).")
    deck.text("Caveats", "What this does not prove.",
              "Simulated data: I chose the size of the Eid effect, and every year follows the same shape. "
              "Real sales are messier.\n\n"
              "The model with Eid days matches how the data was built, so treat its score as a best case.\n\n"
              f"{rb['n']} random settings: lining up by Eid beat the calendar model before Eid in "
              f"{rb['aligned_beats_calendar_pre']:.0%} of them; the fuller model beat the rule in {rb['model_beats_aligned_pre']:.0%}.\n\n"
              "Eid dates are approximate; moon sighting can move them by a day.")
    deck.save(png_dir=f"{OUT}/png")


if __name__ == "__main__":
    y = simulate(7, **BASE)
    main = evaluate(y)
    s = summarise(main)

    rng = np.random.default_rng(1)
    runs = []
    for k in range(300):
        p = dict(ramadan=rng.uniform(1.0, 1.3), peak=rng.uniform(1.8, 3.5), closed=rng.uniform(0.2, 0.5),
                 slump=rng.uniform(0.65, 0.95), adha=rng.uniform(1.1, 1.6), noise=rng.uniform(0.08, 0.25),
                 growth=rng.uniform(0.0, 0.15))
        r = summarise(evaluate(simulate(1000 + k, **p)))
        runs.append({f"{m}|{c}": r.loc[m, c] for m in r.index for c in ("weekly_wape", "abs_pre")})
    runs = pd.DataFrame(runs)
    R = dict(base=BASE, test_years=TEST,
             eid_fitr={int(e.year): e.strftime("%d %b") for e in FITR},
             eid_shift_days=float(-np.diff(FITR.day_of_year).mean()), models=s.to_dict("index"),
             by_year=main.to_dict("records"),
             robustness=dict(n=len(runs),
                             median_abs_pre={m: float(runs[f"{m}|abs_pre"].median()) for m in s.index},
                             median_wape={m: float(runs[f"{m}|weekly_wape"].median()) for m in s.index},
                             aligned_beats_calendar_pre=float((runs["eid_aligned|abs_pre"] < runs["calendar|abs_pre"]).mean()),
                             aligned_beats_last_year_pre=float((runs["eid_aligned|abs_pre"] < runs["last_year|abs_pre"]).mean()),
                             model_beats_aligned_pre=float((runs["eid_model|abs_pre"] < runs["eid_aligned|abs_pre"]).mean()),
                             model_beats_aligned_wape=float((runs["eid_model|weekly_wape"] < runs["eid_aligned|weekly_wape"]).mean())))
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
    pd.DataFrame(dict(date=DAYS, units=y.round(), days_to_eid_fitr=OF, days_to_eid_adha=OA)).to_csv(f"{OUT}/simulated_sales.csv", index=False)
    render(y, R)
    print(s.round(3).to_string())
    print(main.pivot(index="year", columns="model", values="pre_eid").round(3))
    print(main.pivot(index="year", columns="model", values="post_eid").round(3))
    print(json.dumps(R["robustness"], indent=1))
