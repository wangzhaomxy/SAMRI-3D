#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
select_qualitative_samples.py

Build qualitative_samples.json for qualitative_study.py: cases where SAMRI-3D clearly
beats every comparison model, spread over as many datasets as possible.

Why two steps
-------------
The saved evaluation scores cannot be used alone. For the SAM2-native models (sam2_small,
gvt_v3) test_vis3d_multi.py writes all labels of a scan into one volume, where a later
label overwrites an earlier one, while qualitative_study.py (like comparison_test.py)
segments one label at a time. Their Dice can therefore be very different in the figure
(e.g. SAM2-Small, AMOSMR right kidney: 0.00 saved, 0.91 in the figure). So:

  1. candidates  pick more cases than needed from the saved scores
     -> run sam2_small + gvt_v3 on them with qualitative_study.py --skip-figures
  2. finalize    keep only cases that SAMRI-3D still wins with those new scores

The other comparison models give identical Dice in both scripts, so their saved scores
are used until they have been run for the figure.

Selection rule (both steps)
---------------------------
margin = SAMRI-3D Dice - best comparison Dice, for the same scan and label.
  tier A: Dice >= 0.70 and margin >= 0.10
  tier B: Dice >= 0.60 and margin >= 0.05
  tier C: Dice >= 0.50 and margin >= 0.02
Datasets take turns. The first turn accepts any tier, so every dataset with a usable case
is represented; later turns take tiers A and B, and tier C only fills what is left.
Within a dataset: best tier first, then scans and structures not used yet, then margin.
In finalize, cases from the previous figure that still qualify are kept first.

These are cases chosen because SAMRI-3D wins. The output records the rule and how often
SAMRI-3D is best over the whole test set ("selection"); say so in the figure caption.

Usage
-----
python select_qualitative_samples.py candidates \
    --results sam2_small=... sam_med3d=... medical_sam2=... samed2=... gvt_v3=... \
    --existing-volumes /path/to/qualitative/pred_volumes \
    --num 200 --out qualitative_candidates.json

python select_qualitative_samples.py finalize \
    --candidates qualitative_candidates.json \
    --pred-volumes /path/to/qualitative_100/pred_volumes \
    --num 100 --out qualitative_samples_100.json
    # if MedSAM2 / SLM-SAM2 will be in the figure, SAMRI-3D must beat them too:
    #   --results medsam2=/path/medsam2_boxfix.pkl slm_sam2=/path/slm_sam2_box.pkl
"""

import argparse
import csv
import json
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

OURS = "gvt_v3"
RERUN_KEYS = ("sam2_small", OURS)  # saved Dice != figure Dice (see "Why two steps")
RIVALS = ("sam2_small", "sam_med3d", "medical_sam2", "samed2")
OPT_IN_RIVALS = ("medsam2", "slm_sam2")
TIERS = (("A", 0.70, 0.10), ("B", 0.60, 0.05), ("C", 0.50, 0.02))  # name, min Dice, min margin

_KNEE = {1: "Bone(Femur)", 2: "Cartilage(Femur)", 3: "Bone(Tibia)", 4: "Cartilage(Tibia)",
         5: "Patella", 6: "Cartilage(Patella)"}
# dataset -> (area, {label id: name} or one name for every id). Ids without a name keep
# their number.
DATASETS = {
    "AMOSMR": ("Abdominal", {
        1: "Spleen", 2: "Right Kidney", 3: "Left Kidney", 4: "Gallbladder", 5: "Esophagus",
        6: "Liver", 7: "Stomach", 8: "Aorta", 9: "Inferior Vena Cava", 10: "Pancreas",
        11: "Right Adrenal Gland", 12: "Left Adrenal Gland", 13: "Duodenum",
        14: "Right Ureter", 15: "Prostate"}),
    "BraTS_FLAIR": ("Brain", "Brain Tumor"),
    "BraTS_T1": ("Brain", "Brain Tumor"),
    "BraTS_T1CE": ("Brain", "Brain Tumor"),
    "Heart": ("Cardiac", "Heart"),
    # Not "Bone": id 4 was checked on the images and is the rectum.
    "HipMRI": ("Pelvis", {3: "Bladder", 4: "Rectum", 5: "Prostate"}),
    "ISLES2022_ADC": ("Brain", "Ischemic Stroke"),
    "ISLES2022_DWI": ("Brain", "Ischemic Stroke"),
    "MSD_BrainTumour": ("Brain", {1: "Edema", 2: "Non-enhancing tumor", 3: "Enhancing tumour"}),
    "MSD_Heart": ("Cardiac", "Heart"),
    "MSD_Hippocampus": ("Brain", {1: "Anterior Hippocampus", 2: "Posterior Hippocampus"}),
    "MSD_Prostate": ("Prostate", {1: "Prostate Peripheral Zone", 2: "Prostate Central Zone"}),
    "MSK_FLASH": ("Knee/MSK", _KNEE),
    "MSK_PD": ("Knee/MSK", _KNEE),
    "MSK_T2": ("Knee/MSK", _KNEE),
    "MSK_shoulder": ("Knee/MSK", {180: "Scapula cartilage", 225: "Humerus cartilage"}),
    "OAIAKOA": ("Knee/MSK", _KNEE),
    "OAI_imorphics_dess_sag": ("Knee/MSK", {}),
    "OAI_imorphics_flash_cor": ("Knee/MSK", {}),
    "OAI_imorphics_tse_sag": ("Knee/MSK", {}),
    "ZIB_OAI": ("Knee/MSK", {k: v for k, v in _KNEE.items() if k <= 4}),
    "PROMISE": ("Prostate", "Prostate"),
    "Picai": ("Prostate", "Prostate"),
    "ProstateADC": ("Prostate", "Prostate"),
    "ProstateT2": ("Prostate", "Prostate"),
    "QIN-PROSTATE-Lesion": ("Prostate", {2: "Prostate Peripheral Zone", 3: "Prostate Central Zone"}),
    "QIN-PROSTATE-Prostate": ("Prostate", "Prostate"),
    "SpineMR": ("Spine", "Vertebrae"),
    "WMH_FLAIR": ("Brain", "White Matter Hyperintensity"),
    "WMH_T1": ("Brain", "White Matter Hyperintensity"),
    "crossmoda": ("Head/Neck", {1: "Vestibular Schwannoma", 2: "Vestibular Schwannoma",
                                3: "Cochlea", 4: "Cochlea", 5: "Extra-meatal part of VS"}),
    "totalseg_mr": ("Whole body", "Total body MRI"),
    "ACDC": ("Cardiac", {1: "Myocardium", 2: "Left Ventricle", 3: "Right Ventricle"}),
    "CervicalCancer": ("Pelvis/Gyn", "Cervix Cancer"),
}

Key = Tuple[str, str, int]  # (dataset, img_path, label_id)


def label_name(dataset: str, label_id: int) -> str:
    names = DATASETS.get(dataset, ("", {}))[1]
    return names if isinstance(names, str) else names.get(label_id, str(label_id))


def case_key(case: Dict) -> Key:
    return case["dataset"], case["img_path"], int(case["label_id"])


def case_slot(case: Dict) -> Tuple[str, str, str]:
    """What names a case folder in qualitative_study.case_uid: two labels of one scan
    with the same name would overwrite each other, so only one of them may be picked."""
    return case["dataset"], case["img_path"], case["label"]


def load_results(items: Optional[List[str]]) -> Dict[str, Dict[Key, Dict]]:
    """['model=path.pkl', ...] -> {model: {(dataset, img_path, label_id): row}}"""
    out = {}
    for item in items or []:
        model, _, path = item.partition("=")
        if model not in RIVALS + OPT_IN_RIVALS + (OURS,) or not path:
            raise SystemExit(f"--results expects model=path.pkl, got: {item}")
        with open(path, "rb") as f:
            record = pickle.load(f)
        out[model] = {(ds, r["img_name"], int(r["label"])): r for ds, rows in record.items() for r in rows}
        print(f"  {model:<13} {len(out[model])} rows  {path}")
    return out


def score(case: Dict, rivals: List[str]) -> Optional[Dict]:
    """{case, ours, rival, margin, tier}, or None if SAMRI-3D does not win clearly
    enough or any Dice is missing (a missing rival must never count as a win)."""
    dice = case["dice"]
    if any(not isinstance(dice.get(k), (int, float)) or math.isnan(dice[k]) for k in [OURS, *rivals]):
        return None
    ours, rival = dice[OURS], max(rivals, key=lambda k: dice[k])
    margin = ours - dice[rival]
    for rank, (_, min_dice, min_margin) in enumerate(TIERS):
        if ours >= min_dice and margin >= min_margin:
            return {"case": case, "ours": ours, "rival": rival, "margin": margin, "tier": rank}
    return None


def pick_balanced(pool: List[Dict], num: int, chosen: List[Dict], tier_c_up_to: int = 1) -> List[Dict]:
    """Add cases from pool to `chosen` (cases already kept) until there are `num`.
    Tier C is open to a dataset until it has `tier_c_up_to` cases."""
    chosen = list(chosen)
    slots = {case_slot(c["case"]) for c in chosen}
    by_ds = defaultdict(list)
    for c in pool:
        by_ds[c["case"]["dataset"]].append(c)
    count = Counter(c["case"]["dataset"] for c in chosen)
    scans = Counter(c["case"]["img_path"] for c in chosen)
    names = Counter((c["case"]["dataset"], c["case"]["label"]) for c in chosen)
    last_tier = len(TIERS) - 1

    def best_of(ds: str, allow_last: bool) -> Optional[Dict]:
        free = [c for c in by_ds[ds] if case_slot(c["case"]) not in slots
                and (allow_last or c["tier"] < last_tier)]
        return min(free, default=None, key=lambda c: (
            c["tier"], scans[c["case"]["img_path"]] + names[(ds, c["case"]["label"])], -c["margin"]))

    while len(chosen) < num:
        # Next pick goes to the least-represented dataset that still has a case
        # (beyond tier_c_up_to, tier C is used only once A and B have run out).
        options = [(ds, best_of(ds, allow_last=count[ds] < tier_c_up_to)) for ds in by_ds]
        options = [o for o in options if o[1]] or [
            o for o in ((ds, best_of(ds, allow_last=True)) for ds in by_ds) if o[1]]
        if not options:
            break
        ds, c = min(options, key=lambda o: (count[o[0]], o[1]["tier"], -o[1]["margin"]))
        chosen.append(c)
        slots.add(case_slot(c["case"]))
        count[ds] += 1
        scans[c["case"]["img_path"]] += 1
        names[(ds, c["case"]["label"])] += 1
    return chosen


def load_existing(volumes_dir: Optional[str]) -> Tuple[List[Dict], List[Dict]]:
    """Cases of the previous figure, read from its pred_volumes/*/case_meta.json."""
    groups: Dict[str, List[Dict]] = {"showcase": [], "failure": []}
    if volumes_dir:
        for meta_path in sorted(Path(volumes_dir).glob("*/case_meta.json")):
            meta = json.loads(meta_path.read_text())
            case = dict(meta["case"], label_id=int(meta["label_id"]), existing=True)
            case["label"] = label_name(case["dataset"], case["label_id"])
            groups[meta["group"]].append(case)
        if not groups["showcase"]:
            raise SystemExit(f"No showcase case_meta.json found under {volumes_dir}")
    return groups["showcase"], groups["failure"]


def report(chosen: List[Dict], title: str, others: Tuple[Dict, ...] = ()) -> None:
    per_ds = Counter(c["case"]["dataset"] for c in chosen)
    tiers = Counter(TIERS[c["tier"]][0] for c in chosen)
    print(f"\n{title}: {len(chosen)} cases from {len(per_ds)} datasets, "
          f"tiers {dict(sorted(tiers.items()))}")
    for ds, n in sorted(per_ds.items()):
        print(f"  {ds:<26}{n:>3}")
    absent = sorted(set(DATASETS) - set(per_ds) - {c["dataset"] for c in others})
    print(f"  Datasets without a case: {absent or 'none'}")


def write_json(out: str, best: List[Dict], failure: List[Dict], selection: Dict) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"best": best, "failure": failure, "selection": selection}, indent=2) + "\n")
    print(f"\nWrote {out}  ({len(best)} best + {len(failure)} failure)")


def run_candidates(args) -> None:
    results = load_results(args.results)
    missing = [k for k in (*RIVALS, OURS) if k not in results]
    if missing:
        raise SystemExit(f"--results is missing: {missing}")
    rivals = [k for k in RIVALS + OPT_IN_RIVALS if k in results]
    existing, failure = load_existing(args.existing_volumes)
    taken = {case_key(c) for c in existing + failure}

    pool, total, wins = [], 0, 0
    for key, row in results[OURS].items():
        dataset, img_path, label_id = key
        dice = {m: float(rows[key]["dice"]) for m, rows in results.items() if key in rows}
        total += 1
        wins += all(k in dice and dice[OURS] > dice[k] for k in rivals)
        if key in taken:
            continue
        c = score({
            "dataset": dataset, "area": DATASETS.get(dataset, ("",))[0],
            "label": label_name(dataset, label_id), "label_id": label_id,
            "img_path": img_path, "mask_path": row["mask_name"],
            "cut_idx": int(row["cut_idx"]), "cut_axis": int(row["cut_axis"]),
            "voxel_pct": float(row["voxel_percentage"]), "dice": dice,
        }, rivals)
        if c:
            pool.append(c)

    # A new case may not reuse the folder name of a case from the previous figure.
    used = {case_slot(c) for c in existing + failure}
    # Small datasets also get tier C spares: some candidates will fail the rerun, and
    # one failure should not cost a whole dataset.
    chosen = pick_balanced([c for c in pool if case_slot(c["case"]) not in used], args.num, [],
                           tier_c_up_to=6)
    report(chosen, "New candidates", others=tuple(existing))
    print(f"\nSAMRI-3D is best in {wins}/{total} ({wins / total:.1%}) of all test targets (saved scores).")
    write_json(args.out, existing + [c["case"] for c in chosen], failure, {
        "step": "candidates", "rivals": rivals, "tiers": TIERS,
        "test_targets": total, "test_targets_samri3d_best": wins})


def run_finalize(args) -> None:
    samples = json.loads(Path(args.candidates).read_text())
    extra = load_results(args.results)
    rivals = list(RIVALS) + [k for k in OPT_IN_RIVALS if k in extra]
    metas = {}
    for meta_path in Path(args.pred_volumes).glob("*/case_meta.json"):
        meta = json.loads(meta_path.read_text())
        metas[(meta["case"]["dataset"], meta["case"]["img_path"], int(meta["label_id"]))] = meta

    def with_new_scores(case: Dict) -> Optional[Dict]:
        new = metas.get(case_key(case), {}).get("computed_dice", {})
        if any(not isinstance(new.get(k), (int, float)) or math.isnan(new[k]) for k in RERUN_KEYS):
            return None
        dice = dict(case["dice"])
        dice.update({m: float(rows[case_key(case)]["dice"])
                     for m, rows in extra.items() if case_key(case) in rows})
        dice.update({k: v for k, v in new.items() if isinstance(v, (int, float)) and not math.isnan(v)})
        return dict(case, dice=dice)

    rerun = [c for c in map(with_new_scores, samples["best"]) if c]
    not_run = len(samples["best"]) - len(rerun)
    if not rerun:
        raise SystemExit(f"None of the candidates has been run with {RERUN_KEYS} in {args.pred_volumes}.")
    pool = [c for c in (score(case, rivals) for case in rerun) if c]
    print(f"Candidates: {len(samples['best'])} | without new scores: {not_run} | "
          f"SAMRI-3D still wins clearly: {len(pool)} | dropped: {len(rerun) - len(pool)}")
    old = [c for c in rerun if c.get("existing")]
    kept = [c for c in pool if c["case"].get("existing")]
    kept_keys = {case_key(c["case"]) for c in kept}
    print(f"Previous showcase cases kept: {len(kept)} of {len(old)}; dropped:")
    for case in old:
        if case_key(case) not in kept_keys:
            print(f"  {case['dataset']} / {case['label']}: ours {case['dice'][OURS]:.2f}, best comparison "
                  f"{max((case['dice'].get(k, float('nan')) for k in rivals), default=float('nan')):.2f}")

    chosen = pick_balanced(pool, args.num, kept[:args.num])
    report(chosen, "Final selection")
    if len(chosen) < args.num:
        print(f"[WARN] only {len(chosen)} of {args.num} cases qualify: rerun 'candidates' with a larger --num.")
    chosen.sort(key=lambda c: (c["case"]["dataset"], -c["margin"]))
    failure = [with_new_scores(c) or c for c in samples["failure"]]
    write_json(args.out, [c["case"] for c in chosen], failure,
               dict(samples["selection"], step="finalize", rivals=rivals, pool=len(pool)))

    csv_path = str(Path(args.out).with_suffix(".csv"))
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "label", "label_id", "tier", "samri3d_dice", "best_comparison",
                    "best_comparison_dice", "margin", "img_path"])
        for c in chosen:
            k = c["case"]
            w.writerow([k["dataset"], k["label"], k["label_id"], TIERS[c["tier"]][0], f"{c['ours']:.3f}",
                        c["rival"], f"{k['dice'][c['rival']]:.3f}", f"{c['margin']:.3f}", k["img_path"]])
    print(f"Wrote {csv_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)

    p = sub.add_parser("candidates", help="step 1: pick candidates from saved evaluation scores")
    p.add_argument("--results", nargs="+", required=True, metavar="MODEL=PKL")
    p.add_argument("--existing-volumes", default=None,
                   help="pred_volumes/ of the previous figure; its cases are carried over.")
    p.add_argument("--num", type=int, default=200, help="Number of new candidates (default: 200).")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_candidates)

    p = sub.add_parser("finalize", help="step 2: final selection from the rerun scores")
    p.add_argument("--candidates", required=True)
    p.add_argument("--pred-volumes", required=True,
                   help="pred_volumes/ holding the sam2_small + gvt_v3 reruns of the candidates.")
    p.add_argument("--results", nargs="+", default=None, metavar="MODEL=PKL",
                   help="Extra comparison models SAMRI-3D must also beat (medsam2, slm_sam2).")
    p.add_argument("--num", type=int, default=100, help="Number of showcase cases (default: 100).")
    p.add_argument("--out", required=True)
    p.set_defaults(func=run_finalize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
