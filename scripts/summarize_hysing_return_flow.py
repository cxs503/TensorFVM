"""Compare two archived Case 2 descending-flow ledgers over 1 to 2.5 seconds."""
import argparse
import json
from pathlib import Path


def nominal_windows(run):
    nominal, = (branch for branch in run["branches"] if branch["sigma_factor"] == 1.)
    windows = [window for window in nominal["windows"] if 1. <= window["start_s"] and window["end_s"] <= 2.5]
    if [(w["start_s"], w["end_s"]) for w in windows] != [(1., 1.5), (1.5, 2.), (2., 2.5)]:
        raise ValueError("expected three complete half-second windows")
    return windows


def band_totals(run):
    windows = nominal_windows(run)
    bands = [[0., 0., 0.] for _ in range(4)]
    dx = run["dx_m"]
    for window in windows:
        for quantity, name in enumerate(("downward_mixture_m2", "donor_gas_estimate_m2", "downward_gas_m2")):
            for i, area in enumerate(window["face_columns"][name]):
                x = (i + .5)*dx
                wall_distance = min(x, 1.-x)
                bands[min(3, int(wall_distance/.125))][quantity] += area
    return bands


def contributions(coarse, fine):
    v0, d0, g0 = coarse
    v1, d1, g1 = fine
    terms = dict(coarse_m2=coarse, fine_m2=fine, gas_difference_m2=g1-g0)
    if min(v0, v1) > 0.:
        vmean = .5*(v0+v1)
        terms.update(carrier_m2=.5*(g0/v0+g1/v1)*(v1-v0),
                     donor_fraction_m2=vmean*(d1/v1-d0/v0),
                     reconstructed_strip_m2=vmean*((g1-d1)/v1-(g0-d0)/v0))
    return terms


def donor_balance(run):
    """Sum independent terms that supply downward gas through the lower face."""
    windows = [w["donor_band"] for w in nominal_windows(run)]
    terms = dict(lower_incoming_m2=sum(w["incoming_m2"]["lower"] for w in windows))
    for side in ("upper", "wall_side", "centre_side"):
        terms[side+"_net_incoming_m2"] = sum(w["incoming_m2"][side]-w["outgoing_m2"][side]
                                               for w in windows)
    terms["inventory_drawdown_m2"] = windows[0]["initial_m2"] - windows[-1]["final_m2"]
    terms["cell_correction_m2"] = sum(w["correction_m2"] for w in windows)
    downward = sum(w["outgoing_m2"]["lower"] for w in windows)
    return dict(terms=terms, downward_gas_m2=downward, residual_m2=sum(terms.values())-downward)


def summarize(coarse, fine):
    a, b = band_totals(coarse), band_totals(fine)
    result = dict(window_s=[1., 2.5], wall_distance_edges_m=[0., .125, .25, .375, .5],
                quantities=["downward mixture", "donor gas estimate", "reconstructed downward gas"],
                bands=[contributions(x, y) for x, y in zip(a, b)],
                whole_cut=contributions(list(map(sum, zip(*a))), list(map(sum, zip(*b)))))
    if all("donor_band" in w for run in (coarse, fine) for w in nominal_windows(run)):
        result["donor_balance"] = dict(coarse=donor_balance(coarse), fine=donor_balance(fine))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("fine", type=Path)
    args = parser.parse_args()
    coarse, = json.loads(args.coarse.read_text())
    fine, = json.loads(args.fine.read_text())
    print(json.dumps(summarize(coarse, fine), indent=2, allow_nan=False))
