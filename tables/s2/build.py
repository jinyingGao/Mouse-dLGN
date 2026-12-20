"""Analyze S2 passive properties, spike waveform and current responses."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
import efel

HERE = Path(__file__).resolve().parent
MODELS = {
    1100: "X-like",
    1000: "Y-like",
    1200: "W-like",
    2000: "IN P1 default",
    2100: "IN P1 smaller",
    2200: "IN P1 bigger",
    2300: "IN P2 default",
    2400: "IN P2 smaller",
    2500: "IN P2 bigger",
}


def metrics(i, z):
    def trace(key):
        return z[f"{i}_{key}"]

    t, v = trace("rest")
    rmp = v[t >= round(t[-1]) - 500].mean()
    t, v = trace("neg")
    st, sv = trace("zero")
    dv = v - np.interp(t, st, sv)
    x = t - 200
    peak = dv[(x >= 0) & (x <= 200)].min()
    hi = min(100, x[(x >= 0.5) & (dv <= 0.9 * peak)][0])
    mask = (x >= 0.5) & (x <= hi)
    mag = max(0.01, -dv[mask].min())
    par, _ = curve_fit(
        lambda t, c, a, tau: c + a * np.exp(-t / tau),
        x[mask],
        dv[mask],
        p0=[-mag, mag, 20],
        bounds=([-200, 0, 0.1], [0, 200, 1000]),
        maxfev=20000,
    )
    if i < 2000:
        t, v, current = trace("vc-5")
        t0, v0, c0 = trace("vc0")
        mask = (t >= 28) & (t < 30)
        rin = (v - np.interp(t, t0, v0))[mask].mean() / (
            current - np.interp(t, t0, c0)
        )[mask].mean()
    else:
        rin = dv[(x >= 750) & (x < 800)].mean() / -0.02
    t, v = trace("ap")
    efel.reset()
    efel.set_threshold(-20)
    efel.set_double_setting("interp_step", 0.025)
    efel.set_double_setting("DerivativeThreshold", 20)
    efel.set_int_setting("strict_stiminterval", 1)
    f = efel.get_feature_values(
        [dict(T=t, V=v, stim_start=[200.0], stim_end=[1200.0])],
        ["AP_amplitude", "AP_duration_half_width"],
    )[0]
    p = find_peaks(v, height=-20, prominence=20)[0]
    (peak,) = p[(t[p] >= 200) & (t[p] < 1200)]
    trough = find_peaks(-v, prominence=0.05)[0]
    first = trough[(trough > peak) & (t[trough] < min(1200, t[peak] + 20))][0]
    ahp = v[(t >= 1000) & (t < 1200)].mean() - v[first]
    return [rmp, rin, par[2], f["AP_amplitude"][0], f["AP_duration_half_width"][0], ahp]


def adaptation(peaks):
    isi = np.diff(peaks)
    sai = isi[:3].mean() / isi[-3:].mean() if len(isi) >= 6 else np.nan
    cv = isi.std(ddof=1) / isi.mean() if len(isi) >= 3 else np.nan
    return sai, cv


def gain(currents, rates):
    return np.polyfit(np.asarray(currents, dtype=float) / 1000, rates, 1)[0]


def active(i, folder):
    d = (
        json.loads((HERE / "responses.json").read_text())[str(i)]
        if folder is None
        else json.loads((folder / f"{i}.json").read_text())
    )
    count = np.array(d["counts"])
    if i >= 2000:
        assert ((count >= 2) & (count <= 15)).all()
    return [
        gain(d["currents_pA"], count / (0.5 if i < 2000 else 0.9)),
        *adaptation(d["adaptation_peaks_ms"]),
    ]


def references(out):
    d = json.loads((HERE / "reference_inputs.json").read_text())
    slopes = [gain(*pair) for pair in d["rc_rates"]]
    sai, cv = zip(*(adaptation(t) for t in d["rc_peaks"]))
    with (out / "experimental_checks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "value", "SEM"])
        for k, v in zip(["gain", "SAi", "CV_ISI"], [slopes, sai, cv]):
            assert len(v) == 7
            w.writerow(["RC", k, np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))])
        for i, (px, counts) in enumerate(zip(d["in_pixels"], d["in_counts"]), 1):
            counts = {
                pa: pair for pa, pair in counts.items() if 2 <= np.mean(pair) <= 15
            }
            rates = [np.mean(pair) / 0.9 for pair in counts.values()]
            for k, v in zip(
                ["gain", "SAi", "CV_ISI"], [gain(list(counts), rates), *adaptation(px)]
            ):
                w.writerow([f"IN{i}", k, v, ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--spikes", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    references(args.output)
    template = (HERE / "template.tex").read_text()
    with np.load(HERE / "traces.npz") as z, (args.output / "S2_Table.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Configuration",
                "RMP_mV",
                "Rin_MOhm",
                "tau_ms",
                "gain_Hz_per_nA",
                "AP_amplitude_mV",
                "half_width_ms",
                "AHP_mV",
                "SAi",
                "CV_ISI",
            ]
        )
        for i, name in MODELS.items():
            vals = metrics(i, z)
            gain, sai, cv = active(i, args.spikes)
            vals = vals[:3] + [gain] + vals[3:] + [sai, cv]
            w.writerow([name] + [x if np.isfinite(x) else "NA" for x in vals])
            row = [
                f"{x:,.{n}f}" if np.isfinite(x) else "NA"
                for x, n in zip(vals, [2, 2, 2, 1, 2, 3, 2, 3, 3])
            ]
            row[0] = "$" + row[0] + "$"
            template = template.replace(
                "@ROW@", " & ".join([name] + row) + " " + chr(92) * 2, 1
            )
    assert "@ROW@" not in template
    (args.output / "S2_Table.tex").write_text(template)


if __name__ == "__main__":
    main()
