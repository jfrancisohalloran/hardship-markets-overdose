"""How many of the 49 units (48 contiguous states and DC) fentanyl reached in 2019 or later, by the
half-year dates the paper uses (the companion county study's arr_p1_persist, committed in companion/out/halfyear/analogue_state_timing.csv), and how
many have a bootstrap SD above a year (companion/out/halfyear/arrival_dates_uncertainty.csv). A date of Y.25 is the first half of
year Y, Y.75 the second.

  python -I code/61_late_states.py <analogue_state_timing.csv> <arrival_dates_uncertainty.csv>
"""
import csv
import sys


def main(timing, unc):
    t = [r for r in csv.DictReader(open(timing)) if r["state"] not in ("AK", "HI")]
    a = {r["state"]: float(r["arr_p1_persist"]) for r in t}
    late = sorted(s for s, v in a.items() if v >= 2019)
    very = sorted(s for s, v in a.items() if v >= 2020)
    after = sorted(s for s, v in a.items() if v >= 2021)
    print(f"units: {len(a)}; reached 2019 or later: {len(late)} ({100 * len(late) / len(a):.0f}%) {late}")
    print(f"reached 2020 or later: {len(very)} {very}; reached after 2020, so with no post-arrival year in county data to 2020: {after}")
    u = list(csv.DictReader(open(unc)))
    sd = sorted(r["state"] for r in u if float(r["arr_p1_persist_sd"]) > 1)
    print(f"bootstrap SD above a year: {len(sd)} {sd}; in the contiguous panel: {[s for s in sd if s not in ('AK', 'HI')]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
