"""Create LaTeX table bodies. Layout and captions live in the anonymous paper."""
import data as d


def write(folder, name, lines):
    (folder / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def row(*cells):
    return " & ".join(cells) + r" \\"


def tables(out):
    rules = r"\midrule"
    zh = [row("Condition", "$n$", "Base", "Instruct"), rules]
    for i, (label, n, values) in enumerate(d.accuracy_rows()):
        if i in (2, 4):
            zh.append(rules)
        if i >= 5:
            label = r"\quad " + label
        zh.append(row(label, str(n), *(f"{100*x:.2f}" for x in values)))
    write(out, "reviews", zh)

    kv = [row("History intervention", "ID", "OOD", "MSE"), rules]
    for key, label in [
            ("full", "Full history"), ("selected", "Layers 1--3"), ("layer", "Layer 1"),
            ("top", "Top eight heads"), ("all_hidden", "All outcomes"),
            ("end", r"\textsc{End} alone"), ("no_history", "Empty history"),
            ("broken_A", "Mismatched pairs"), ("norm", "Matched noise")]:
        if key == "no_history":
            kv.append(rules)
        kv.append(row(label, *(f"{100*d.recovery(k, key)[0]:.1f}" for k in ("cont", "ood")),
                      f"{d.donor(key):.3f}"))
    write(out, "transfer", kv)

    err = [row("Component", "ID", "OOD", "Share"), rules]
    for key, name in [("oracle", "Irreducible risk"), ("info", "Information loss"),
                      ("bias", "Response bias"), ("direction", r"\quad Direction"),
                      ("scale", r"\quad Scale"), ("intercept", r"\quad Intercept"),
                      ("nonlinear", r"\quad Nonlinearity"), ("obs_model", "Observed MSE")]:
        if key == "obs_model":
            err.append(rules)
        a, b = [0.488 if key == "oracle" else d.error(k, 8, key) for k in ("cont", "ood")]
        share = "--" if key in ("info", "obs_model", "oracle") else f"{100*b/d.error('ood', 8, 'bias'):.1f}" + r"\%"
        err.append(row(name, f"{a:.4f}", f"{b:.4f}", share))
    write(out, "risk", err)

    labels = {"local.first.skill": "First half", "local.last.skill": "Last half",
              "local.interaction.skill": "Interaction", "local_minus_broken.interaction.skill": "Interaction gap",
              "relay.first.slope": "Relay", "relay_minus_broken.first.slope": "Relay gap"}
    test = [row("ID test", "Est.", "Simultaneous CI"), rules]
    for key in d.controls:
        if key == "relay.first.slope":
            test.append(rules)
        r = d.main["cont", key]
        test.append(row(labels[key], f"{r['estimate']:.3f}", f"[{r['family_low']:.3f}, {r['family_high']:.3f}]"))
    write(out, "tests", test)

    out_rows = [row("Quantity", "137", "419", "827", "Pooled"), rules]

    def add(label, nums, signed=False, precision=4):
        fmt = ("+" if signed else "") + f".{precision}f"
        out_rows.append(row(label, *(f"$" + format(x, fmt) + "$" for x in nums)))

    for domain, key, label in [("cont", "cont", "Wide, ID"), ("ood", "cont", "Wide, OOD"),
                                ("cont", "bank", "Four, ID")]:
        est = d.risk["risk_by_seed"][domain]["8"]
        add(label, [est[f"{key}_{s}"] for s in d.SEEDS] + [d.risk["j_curves"][domain]["8"][key]])
    out_rows.append(rules)
    for dom, name, label in [("cont", "local.interaction.skill", "Local, ID"),
                             ("cont", "relay.first.slope", "Relay, ID"),
                             ("ood", "relay.first.slope", "Relay, OOD")]:
        add(label, d.seeds(d.main[dom, name]))
    out_rows.append(rules)
    for m, w, name in [("cont", "base", "Wide, ID"), ("cont", "turned", "Wide, OOD"),
                       ("alt", "turned", "Narrow, OOD")]:
        add(name, d.seeds(d.iso_row(m, window=w)), True)
    add(r"Wide, $\Delta^\circ$", d.seeds(d.angle["turned", "1.0", "degrees", "difference"]), True, 2)
    write(out, "seeds", out_rows)
