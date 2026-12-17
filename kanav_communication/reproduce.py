"""Regenerate the paper's main tables and figures from scored observations."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from commshift import activation, benchmarks, coding, diagnostics, solo, telecom
from commshift.common import ROOT, Estimates, rows, save
from commshift.integrity import check_inputs


def analyze(out: Path, intervals=False, figures=False, checksums=True):
    if checksums:
        count = check_inputs()
        print(f"Verified {count} input files.")
    out = out.resolve()
    if out == ROOT or any(
        out.is_relative_to(ROOT / d)
        for d in ("commshift", "experiments", "data", "tests", "docs", ".git")
    ):
        raise ValueError("Choose a separate directory for generated files.")
    out.mkdir(parents=True, exist_ok=True)
    est = Estimates(intervals)
    screen = benchmarks.summarize(rows("benchmarks/attempts.csv"), est, out)
    editors = benchmarks.editors(out)
    checks = solo.summarize(out)
    h = telecom.summarize_workflow(est, out)
    g = telecom.summarize_notices(est, out)
    a = activation.summarize(out)
    d = diagnostics.summarize(est, out)
    p = coding.planning(est, out)
    c = coding.ceiling(est, out)
    save(out / "contrasts.csv", est.results)
    if figures:
        from commshift.figures import draw

        draw(out)
    direct, silent = h["w02"], h["w03"]
    strict = c["by_arm"]["cap10"]
    result = f"""# The Communication Tax

Results from the archived observations. Each row in a matched comparison has the same task, solver and user configuration.

## How often did scores fall?

The strict rule scored below both controls in {screen["lower_settings"]} of {screen["settings"]} settings and {screen["lower_pairs"]} of {screen["pairs"]} model–setting pairs. These are directional counts. The two panels together contain {screen["rows"]:,} matched rows, including shared controls.

The reply instruction also affected checks without a responding user. On the shared SQL wave, the number of distinct successful alternatives fell from {checks["sql", "shared", "base"]["alternatives"]} to {checks["sql", "shared", "plain"]["alternatives"]} with minimization. On {checks["mini", "paired", "base"]["tasks"]} standard-input coding tasks, the average number of visible extra test inputs fell from {checks["mini", "paired", "base"]["mean_per_task"]:.2f} to {checks["mini", "paired", "plain"]["mean_per_task"]:.2f}.

## Who should shorten the reply?

| Haiku on 80 workflow tasks | Direct | Silent |
| --- | ---: | ---: |
| Failures in {direct["trials"]} attempts | {direct["failures"]} | {silent["failures"]} |
| Delivered words per conversation | {direct["words"]:.1f} | {silent["words"]:.1f} |
| Messages of at most ten words | {direct["within_limit_pct"]:.1f}% | {silent["within_limit_pct"]:.1f}% |
| Passed with every generated reply within ten words | {direct["joint"]} | {silent["joint"]} |

This amounts to an {100 * (1 - silent["failures"] / direct["failures"]):.1f}% relative reduction in failures and a {100 * (silent["passes"] - direct["passes"]) / direct["trials"]:.2f} percentage point gain in success. On CAR-bench, Sonnet scored {editors["rw10"]:.0f}% with the ten-word editor and {editors["rwkeep"]:.0f}% with an editor instructed to retain every option and fact.

## Does the solver know?

Gemma under the default manual, pooling Sonnet and GLM customers. Each condition has {g["s01"]["trials"]:,} trials.

| Comparison | First | Second |
| --- | ---: | ---: |
| Editor active, silent vs announced | {g["s03"]["success"]:.1f}% | {g["s04"]["success"]:.1f}% |
| Editor inactive, spelling vs shortening notice | {g["s12"]["success"]:.1f}% | {g["s11"]["success"]:.1f}% |
| Revised manual, silent vs announced | {g["s15"]["success"]:.1f}% | {g["s16"]["success"]:.1f}% |

## What changed before a reply?

In 154 private lookup decisions, Gemma assigned the next call token mean probability {a["spelling"]["mean"]:.2f}% with the spelling notice, {a["final_swap"]["mean"]:.2f}% after the final-step memory swap and {a["ten_words"]["mean"]:.2f}% with the ten-word notice. Waiting was permitted. These probabilities measure timing.

Haiku asked for a speed test first in {d["speed"]["base"]}/80 replies without a rule and {d["speed"]["cap10"]}/80 with the strict rule. In a separate test under the strict rule, supplying a completed speed exchange yielded {d["exchanges"]["network_speed"]}/48 repairs on data faults. Supplying a Wi-Fi exchange yielded {d["exchanges"]["network_wifi"]}/48. Both yielded {d["exchanges"]["wifi_wifi"]}/48 on Wi-Fi faults.

## How much could a perfect programmer recover?

Across 24 functions, no rule yielded {p["none"]["passes"]}/288 passes, “Be concise.” yielded {p["concise0"]["passes"]} and the strict rule yielded {p["cap10"]["passes"]}.

On the separate 32-function test, all {c["pairs"]} pairs of specifications required distinguishable answers. Under the strict rule, the observed questions left room for at most {strict["maximum"]}/{strict["profiles"]:,} passes. The no-rule programs achieved {c["by_arm"]["base"]["audited"]} after auditing. Both scores and the changed targets are in the CSV files.

See [contrasts.csv](contrasts.csv) for paired estimates. {"Intervals are included." if intervals else "Run with --intervals to include the bootstrap intervals."}
"""
    (out / "results.md").write_text(result, encoding="utf-8")
    print(f"Rebuilt {screen['rows']:,} matched rows and {c['trees']} coding trees.")
    print(
        f"Haiku failures with direct prompting and silent editing were {direct['failures']} and {silent['failures']} out of {direct['trials']}."
    )
    print(
        f"Gemma passed {g['s03']['pooled']} with silent editing and {g['s04']['pooled']} when told, out of {g['s03']['trials']:,}."
    )
    print(f"Read {out / 'results.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "build",
        help="Destination for regenerated results (default build/)",
    )
    parser.add_argument(
        "--intervals", action="store_true", help="Run the seeded paired bootstrap using NumPy"
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Render five vector PDFs using ReportLab and Matplotlib",
    )
    parser.add_argument("--all", action="store_true", help="Compute intervals and render figures")
    parser.add_argument(
        "--skip-checksums",
        action="store_true",
        help="Allow custom inputs. Structural checks still run.",
    )
    args = parser.parse_args()
    intervals, figures = args.all or args.intervals, args.all or args.figures
    packages = (["numpy"] if intervals else []) + (["matplotlib", "reportlab"] if figures else [])
    missing = [p for p in packages if find_spec(p) is None]
    if missing:
        parser.error(
            f"Missing {', '.join(missing)}. Install requirements.txt or run without optional flags."
        )
    try:
        analyze(args.output, intervals, figures, not args.skip_checksums)
    except (ValueError, OSError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
