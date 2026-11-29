#!/bin/bash --login
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --job-name=SAMRI3D_qual
#SBATCH --time=0-06:00:00
#SBATCH --partition=gpu_rocm
#SBATCH --gres=gpu:mi300x:1
#SBATCH --qos=gpu
#SBATCH --account=a_ai_collab
#SBATCH -o /scratch/user/s4670484/SAMRI2_log/slurm-qualitative-%j.output
#SBATCH -e /scratch/user/s4670484/SAMRI2_log/slurm-qualitative-%j.error
#SBATCH --mail-type=ALL
#SBATCH --mail-user=zhao.wang1@uq.edu.au
#
# The whole 100-case qualitative figure in one job:
#   1. check   the environment of every model, then the SAMRI-3D weights (4 known scans)
#   2. rerun   sam2_small + gvt_v3 on all candidates (the long step)
#   3. select  the final 100 cases from the new scores
#   4. compare each comparison model on those cases, in its own environment
#   5. draw    the square figures
#
# Submit (from any directory):
#   S=/scratch/user/s4670484/SAMRI2/slurm_qualitative.sh
#   sbatch --export=ALL,CHECK_ONLY=1 --time=0-00:30:00 $S      # step 1 only
#   sbatch $S                                                  # everything
# Another card: add e.g. --partition=gpu_cuda --gres=gpu:a100:1 to both commands.
# If a job is cut or a step fails, submit the same command again: finished steps are
# skipped. The results are in $OUT (below).
#
# Environments
#   sam2_small, gvt_v3, selection, drawing: the default for the card (bunya_common.sh),
#     i.e. samri-mi300 on MI300X, .../conda/samri-mi355x on MI355X, samri on NVIDIA cards.
#   Comparison models: the model's own environment in $ENV_DIR if there is one, otherwise
#     the default. Folder names match without case, "-" or "_" (SAM-Med3D = sam_med3d =
#     sammed3d) and may have a suffix (samed2-mi300x); one named for another card is ignored.
#   Each is tested here first (model code + a small GPU calculation). If a model's own
#     environment fails, the default is tried, with a [WARN]. To choose one yourself:
#     sbatch --export=ALL,ENV_SAMED2=/path/or/name $S   (or ENV_SAM_MED3D, ...)
#
# Other settings (pass them with --export=ALL,NAME=value, like CHECK_ONLY)
#   MODELS="sam_med3d medical_sam2 samed2 medsam2"   comparison models to include. medsam2
#     and slm_sam2 also need their finished results file: SAMRI-3D must beat them too.
#   GVT_CKPT=...   SAMRI-3D weights. Step 1 checks them against the results table, because
#     the June figure's Model_save/samri2/samri2_GVT_v3.pth gave different scores.

set -uo pipefail
BASE=${BASE:-/scratch/user/s4670484}
export CODE_ROOT=${CODE_ROOT:-$BASE/SAMRI2}
ENV_DIR=${ENV_DIR:-$BASE/conda}
OUT=${OUT:-$BASE/SAMRI-3D_qualitative/qualitative_100_ep48}
GVT_CKPT=${GVT_CKPT:-$BASE/pretrained_ckpt/samri2_GVT_v3.pth}
SAM2_CKPT=${SAM2_CKPT:-$BASE/pretrained_ckpt/sam2.1_hiera_small.pt}
WEIGHTS=${WEIGHTS:-$BASE/comparison_ckpt}
SLM_CKPT=${SLM_CKPT:-$BASE/Model_save/slm_sam2_samri3d/checkpoints/checkpoint.pt}
MEDSAM2_RESULTS=${MEDSAM2_RESULTS:-$BASE/Eval_results/comparison/medsam2_boxfix/medsam2_boxfix.pkl}
SLM_RESULTS=${SLM_RESULTS:-$BASE/Eval_results/comparison/slm_sam2_box/slm_sam2_box.pkl}
CHECK_ONLY=${CHECK_ONLY:-0}
read -r -a MODELS <<< "${MODELS:-sam_med3d medical_sam2 samed2}"

die() { echo "[ERROR] $*"; exit 1; }
step() { echo; echo "######## $* | $(date '+%F %T')"; }

# Activates the default environment ($ENV) and changes to $CODE_ROOT; sets CARD
source "$CODE_ROOT/comparison/slm_sam2_tools/bunya_common.sh"
DEFAULT_ENV=$ENV
MIOPEN_BASE=${MIOPEN_USER_DB_PATH:-/dev/shm/miopen-${SLURM_JOB_ID:-$$}}
export MPLBACKEND=Agg

WORK=$(mktemp -d "${TMPDIR:-/tmp}/qualitative-XXXXXX") || die "cannot create a temporary folder"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/tmp" "$OUT" || die "cannot create $OUT"
HELPER=$WORK/helper.py
CAND=$CODE_ROOT/qualitative_candidates.json
FINAL=$OUT/qualitative_samples_100.json
VOLUMES=$OUT/pred_volumes

# ---------------------------------------------------------------------------
# Small Python helper: test an environment, make the check list, check results
# ---------------------------------------------------------------------------
cat > "$HELPER" <<'PY'
import json, math, os, statistics, sys
from pathlib import Path

CHECK_DATASETS = ("CervicalCancer", "ProstateT2", "BraTS_T1")  # short scans with one label


def number(x):
    return isinstance(x, (int, float)) and not math.isnan(x)


def key(case):
    return case["dataset"], case["img_path"], int(case["label_id"])


def load(path):
    samples = json.loads(Path(path).read_text())
    return samples["best"], samples["failure"]


def saved_results(volumes):
    """{(dataset, scan, label id): (case folder, Dice per model)}"""
    out = {}
    for p in Path(volumes).glob("*/case_meta.json"):
        m = json.loads(p.read_text())
        out[(m["case"]["dataset"], m["case"]["img_path"], int(m["label_id"]))] = (p.parent, m["computed_dice"])
    return out


def result(results, case, model):
    """Dice of a finished result (valid score and saved volume), otherwise None."""
    folder, dice = results.get(key(case), (None, {}))
    return dice[model] if number(dice.get(model)) and (folder / f"{model}.nii.gz").exists() else None


def cmd_probe(model, env):
    sys.path.insert(0, os.getcwd())
    print(f"    python {sys.executable}")
    if os.path.isabs(env) and os.path.realpath(sys.prefix) != os.path.realpath(env):
        raise SystemExit(f"    the switch failed: this Python belongs to {sys.prefix}")
    import torch
    print(f"    torch {torch.__version__} | hip {torch.version.hip} | cuda {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("    this PyTorch cannot see the GPU (built for another type of card?)")
    x = torch.randn(1, 3, 64, 64, device="cuda")
    torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device="cuda")).sum().item()

    # Import the model's code exactly as its runner in comparison_test.py does
    import qualitative_study  # noqa: F401
    import comparison_test as ct
    from hydra.core.global_hydra import GlobalHydra
    comp = Path.cwd() / "comparison"
    if model == "sam_med3d":
        import medim  # noqa: F401
        sys.path.insert(0, str(comp / "SAM-Med3D-main"))
        from utils.infer_utils import validate_paired_img_gt  # noqa: F401
    elif model == "medical_sam2":
        sys.path.insert(0, str(comp / "Medical-SAM2-main"))
        GlobalHydra.instance().clear()
        from sam2_train.build_sam import build_sam2_video_predictor  # noqa: F401
    elif model == "samed2":
        sys.path.insert(0, str(comp / "SAMed-2"))
        with ct._swap_sam2(comp / "SAMed-2"):
            from predict import MedicalSegmenter  # noqa: F401
    elif model == "medsam2":
        sys.path.insert(0, str(comp / "MedSAM2-main"))
        with ct._swap_sam2(comp / "MedSAM2-main"):
            GlobalHydra.instance().clear()
            from sam2.build_sam import build_sam2_video_predictor_npz  # noqa: F401
    elif model == "slm_sam2":
        with ct._swap_sam2(comp / "SLM-SAM2-main"):
            GlobalHydra.instance().clear()
            from sam2.build_sam import build_sam2_video_predictor  # noqa: F401
    else:
        raise SystemExit(f"    unknown model {model}")
    print(f"    OK on {torch.cuda.get_device_name(0)}")


def cmd_checklist(candidates, out):
    best, _ = load(candidates)
    cases = [c for c in best if c.get("existing") and c["dataset"] in CHECK_DATASETS]
    if not cases:
        raise SystemExit("no case for the weights check in the candidate list")
    Path(out).write_text(json.dumps({"best": cases, "failure": []}))


def cmd_missing(samples, volumes, *models):
    """Print how many results (case x model) are still missing, and how many are needed."""
    best, failure = load(samples)
    results = saved_results(volumes)
    todo = sum(result(results, c, m) is None for c in best + failure for m in models)
    print(todo, len(best + failure) * len(models))


# Limits for rule "typical". Wrong weights shift most cases: the June figure's SAMRI-3D
# weights gave a median difference of 0.015-0.023 and a mean of about -0.02 against the
# results table. The right models gave at most 0.002 for both on another card (A100), where
# a few hard cases still changed a lot (Medical-SAM2 and SAMed-2 run in bfloat16).
MAX_MEDIAN, MAX_MEAN, MAX_MISSING = 0.005, 0.01, 0.05


def cmd_compare(samples, reference, volumes, tolerance, rule, *models):
    """Compare new Dice with the saved scores and list the cases above `tolerance`.
    rule "all": no case may be missing or above the tolerance (SAM2-Small, SAMRI-3D).
    rule "typical" (comparison models): score differences never stop the job. Unusual
    ones (limits above) give a [WARN]; only too many missing results fail. Whether
    SAMRI-3D still wins with the new scores is checked separately (cmd_wins)."""
    best, failure = load(samples)
    known = {key(c): c["dice"] for part in load(reference) for c in part}
    results, ok = saved_results(volumes), True
    for m in models:
        rows, missing = [], []
        for c in best + failure:
            expected = known.get(key(c), {}).get(m, c["dice"].get(m))
            new, name = result(results, c, m), f"{c['dataset']} / {c['label']}"
            if new is None:
                missing.append(name)
            elif number(expected):
                rows.append((abs(new - expected), name, expected, new))
        bad = sorted((r for r in rows if r[0] > float(tolerance)), reverse=True)
        median = statistics.median(r[0] for r in rows) if rows else float("nan")
        mean = statistics.fmean(r[3] - r[2] for r in rows) if rows else float("nan")
        if rule == "all":
            passed, unusual = bool(rows) and not bad and not missing, False
        else:
            passed = bool(rows) and len(missing) <= MAX_MISSING * len(best + failure)
            unusual = median > MAX_MEDIAN or abs(mean) > MAX_MEAN
        ok &= passed
        print(f"  [{'FAIL' if not passed else 'WARN' if unusual else 'ok'}] {m}: {len(rows)} cases compared, median difference {median:.4f}, "
              f"mean {mean:+.4f}, largest {max((r[0] for r in rows), default=float('nan')):.3f}, "
              f"above {tolerance}: {len(bad)}, missing: {len(missing)}")
        for diff, name, expected, new in bad[:5]:
            print(f"         {name}: saved {expected:.3f}, now {new:.3f}")
        for name in missing[:5]:
            print(f"         no result: {name}")
    raise SystemExit(0 if ok else 1)


def cmd_wins(samples, volumes, *rivals):
    """List showcase cases that SAMRI-3D does not lead by 0.02 Dice using the new scores."""
    best, _ = load(samples)
    results, lost = saved_results(volumes), 0
    for c in best:
        ours = result(results, c, "gvt_v3")
        scores = {m: result(results, c, m) for m in rivals}
        top = max((m for m in rivals if scores[m] is not None), key=lambda m: scores[m], default=None)
        if ours is None or top is None or ours - scores[top] < 0.02:
            lost += 1
            print(f"  [WARN] {c['dataset']} / {c['label']}: SAMRI-3D {ours}, best comparison {top} "
                  f"{scores.get(top)}  {Path(c['img_path']).name}")
    print(f"  SAMRI-3D leads by at least 0.02 in {len(best) - lost} of {len(best)} showcase cases, "
          f"from {len({c['dataset'] for c in best})} datasets")


globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
PY

# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
plain() { printf '%s' "$1" | tr 'A-Z' 'a-z' | tr -cd 'a-z0-9'; }   # SAM-Med3D -> sammed3d

# run_in_env <env> <command...>: run one command in an environment. The subshell keeps
# the switch from affecting later steps.
run_in_env() {
  local env=$1; shift
  (
    set +u   # conda's own activation scripts may use unset variables
    if [ "$env" != "$DEFAULT_ENV" ]; then
      conda activate "$env" || { echo "    conda activate $env failed"; exit 1; }
    fi
    # One MIOpen cache per environment: they can have different ROCm versions
    export MIOPEN_USER_DB_PATH="$MIOPEN_BASE-$(plain "${env##*/}")"
    export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
    mkdir -p "$MIOPEN_USER_DB_PATH"
    "$@"
  )
}

# own_envs <model>: the model's environments in $ENV_DIR, one per line. Ones named for
# this card come first; ones named for another card are left out.
own_envs() {
  local names dir folder n exact="" general=""
  case "$1" in
    medical_sam2) names="medicalsam2 medicasam2" ;;   # the weights folder is spelled "medica_sam2"
    *)            names=$(plain "$1") ;;
  esac
  for dir in "$ENV_DIR"/*/ "$ENV_DIR"/envs/*/; do
    dir=${dir%/}
    [ -x "$dir/bin/python" ] || continue
    folder=$(plain "${dir##*/}")
    for n in $names; do
      [[ $folder == *"$n"* ]] || continue
      if [[ $folder =~ mi300|mi355|mi210|h100 ]]; then
        [[ $folder == *"${CARD%x}"* ]] && exact+="$dir"$'\n'
      else
        general+="$dir"$'\n'
      fi
      break
    done
  done
  printf '%s%s' "$exact" "$general"
}

declare -A MODEL_ENV
choose_env() {
  local model=$1 override="ENV_${1^^}" env own
  local -a options=()
  if [ -n "${!override:-}" ]; then
    options=("${!override}")
  else
    mapfile -t options < <(own_envs "$model")
    own=${#options[@]}
    [ "$own" -eq 0 ] && echo "  $model: no environment of its own in $ENV_DIR, using the default"
    options+=("$DEFAULT_ENV")
  fi
  for env in "${options[@]}"; do
    echo "  $model: testing $env"
    if run_in_env "$env" python "$HELPER" probe "$model" "$env" > "$WORK/probe.log" 2>&1; then
      grep '^    ' "$WORK/probe.log"
      MODEL_ENV[$model]=$env
      return 0
    fi
    echo "  [WARN] $model cannot run in $env:"
    tail -n 6 "$WORK/probe.log" | sed 's/^ */      /'
  done
  return 1
}

# ---------------------------------------------------------------------------
# 1. Checks: stop within minutes if something is wrong
# ---------------------------------------------------------------------------
step "1/5 check files, environments and weights"
gpu_preflight hydra iopath SimpleITK skimage scipy matplotlib || exit 1
require_paths "$CAND" "$CODE_ROOT/select_qualitative_samples.py" "$SAM2_CKPT" || exit 1
[ -f "$GVT_CKPT" ] || die "SAMRI-3D weights not found: $GVT_CKPT (set GVT_CKPT to the right file)"
grep -q -- '--crop-mode' "$CODE_ROOT/qualitative_study.py" || die "qualitative_study.py in $CODE_ROOT is out of date (run git pull)"

RESULTS=()       # extra scores that SAMRI-3D must also beat
for m in "${MODELS[@]}"; do
  case "$m" in
    sam_med3d) require_paths "$WEIGHTS/sam_med3d" || exit 1 ;;
    medical_sam2) require_paths "$WEIGHTS/medica_sam2" || exit 1 ;;
    samed2) require_paths "$WEIGHTS/samed2" || exit 1 ;;
    medsam2) require_paths "$WEIGHTS/MedSAM2" "$MEDSAM2_RESULTS" || exit 1; RESULTS+=("medsam2=$MEDSAM2_RESULTS") ;;
    slm_sam2) require_paths "$SLM_CKPT" "$SLM_RESULTS" || exit 1; RESULTS+=("slm_sam2=$SLM_RESULTS") ;;
    *) die "unknown model '$m' in MODELS" ;;
  esac
done

echo "Default environment: $DEFAULT_ENV"
echo "Environments in $ENV_DIR: $(ls "$ENV_DIR" 2>/dev/null | tr '\n' ' ')"
FAILED=()
for m in "${MODELS[@]}"; do choose_env "$m" || FAILED+=("$m"); done
echo; echo "Environment used for each model:"
for m in "${MODELS[@]}"; do echo "  $m -> ${MODEL_ENV[$m]:-NONE}"; done
[ ${#FAILED[@]} -eq 0 ] || die "no working environment for: ${FAILED[*]}. Fix it, set ENV_<MODEL>, or leave the model out of MODELS."

# study <arguments...>: qualitative_study.py inference with the shared settings
study() {
  python qualitative_study.py --tmp-dir "$WORK/tmp" --skip-figures --sam2-small-ckpt "$SAM2_CKPT" \
    --gvt-v3-ckpt "$GVT_CKPT" --weights-dir "$WEIGHTS" --slm-sam2-ckpt "$SLM_CKPT" "$@"
}

# The key changes with the candidate list or the weights, so old results are never reused
KEY="$(cksum < "$CAND") | $GVT_CKPT $(cksum < "$GVT_CKPT") | $SAM2_CKPT $(wc -c < "$SAM2_CKPT")"
RERUN_DONE=$OUT/.rerun_done
FINAL_DONE=$OUT/.select_done

if [ "$CHECK_ONLY" = 1 ] || [ "$(cat "$RERUN_DONE" 2>/dev/null)" != "$KEY" ]; then
  echo; echo "SAMRI-3D weights: $GVT_CKPT"
  echo "Weights check on single-label scans (tolerance 0.01 against the results table):"
  python "$HELPER" checklist "$CAND" "$WORK/check.json" || exit 1
  study --samples-json "$WORK/check.json" --output-dir "$WORK/check" --models sam2_small gvt_v3 \
    > "$WORK/check.log" 2>&1 || { tail -n 20 "$WORK/check.log"; die "the weights check crashed"; }
  python "$HELPER" compare "$WORK/check.json" "$CAND" "$WORK/check/pred_volumes" 0.01 all sam2_small gvt_v3 || {
    tail -n 20 "$WORK/check.log"
    die "these weights or this card do not match the results table"; }
fi
if [ "$CHECK_ONLY" = 1 ]; then
  echo; echo "CHECK PASSED. Submit without CHECK_ONLY to run everything on this card."
  exit 0
fi

# ---------------------------------------------------------------------------
# 2. SAM2-Small + SAMRI-3D on all candidates
# ---------------------------------------------------------------------------
step "2/5 rerun sam2_small + gvt_v3 on all candidates"
if [ "$(cat "$RERUN_DONE" 2>/dev/null)" = "$KEY" ]; then
  echo "Already done, skipped."
else
  rm -f "$RERUN_DONE" "$FINAL_DONE"
  study --samples-json "$CAND" --output-dir "$OUT" --models sam2_small gvt_v3 || die "step 2 failed"
  read -r TODO TOTAL <<< "$(python "$HELPER" missing "$CAND" "$VOLUMES" sam2_small gvt_v3)"
  echo "Missing results: ${TODO:-?} of ${TOTAL:-?}"
  [ -n "${TOTAL:-}" ] && [ $(( TODO * 20 )) -le "$TOTAL" ] || die "more than 5% of the results are missing; see the errors above"
  echo "$KEY" > "$RERUN_DONE"
fi

# ---------------------------------------------------------------------------
# 3. Choose the final 100 cases
# ---------------------------------------------------------------------------
step "3/5 select the final cases"
SELECT_KEY="$KEY | ${RESULTS[*]:-}"
if [ -f "$FINAL" ] && [ "$(cat "$FINAL_DONE" 2>/dev/null)" = "$SELECT_KEY" ]; then
  echo "Already done, skipped: $FINAL"
else
  SELECT=(python select_qualitative_samples.py finalize --candidates "$CAND"
          --pred-volumes "$VOLUMES" --num 100 --out "$FINAL")
  [ ${#RESULTS[@]} -gt 0 ] && SELECT+=(--results "${RESULTS[@]}")
  "${SELECT[@]}" || die "step 3 failed"
  echo "$SELECT_KEY" > "$FINAL_DONE"
fi

# ---------------------------------------------------------------------------
# 4. Comparison models, each in its own environment
# ---------------------------------------------------------------------------
scores_ok() {   # scores_ok <model>: fails only if results are missing; a pass is kept in $OUT/.checked_<model>
  echo "Comparison with the saved scores:"
  python "$HELPER" compare "$FINAL" "$CAND" "$VOLUMES" 0.02 typical "$1" && echo "${MODEL_ENV[$1]}" > "$OUT/.checked_$1"
}

FAILED=()
for m in "${MODELS[@]}"; do
  step "4/5 $m in ${MODEL_ENV[$m]}"
  read -r TODO TOTAL <<< "$(python "$HELPER" missing "$FINAL" "$VOLUMES" "$m")"
  if [ "${TODO:-1}" = 0 ]; then
    # Complete results are kept, not run again
    if [ -f "$OUT/.checked_$m" ] || scores_ok "$m"; then
      echo "All ${TOTAL} results exist, not run again."
      continue
    fi
  fi
  rm -f "$OUT/.checked_$m"
  run_in_env "${MODEL_ENV[$m]}" study --samples-json "$FINAL" --output-dir "$OUT" --models "$m" \
    || echo "[WARN] $m stopped with an error"
  scores_ok "$m" || FAILED+=("$m")
done
[ ${#FAILED[@]} -eq 0 ] || die "too many missing results: ${FAILED[*]}. No figures were drawn. \
See the errors above, then submit the job again: only these models will be rerun."

echo; echo "Check of the showcase cases with the new scores:"
python "$HELPER" wins "$FINAL" "$VOLUMES" sam2_small "${MODELS[@]}"

# ---------------------------------------------------------------------------
# 5. Draw
# ---------------------------------------------------------------------------
FIGURES=$OUT/figures_square_${SLURM_JOB_ID:-manual}   # new folder per job: no old images mixed in
step "5/5 draw the figures"
python qualitative_study.py --from-volumes "$VOLUMES" --samples-json "$FINAL" --output-dir "$FIGURES" \
  --crop-mode square --models sam2_small "${MODELS[@]}" gvt_v3 \
  --vis-methods vis1 vis2 vis8 vis9 vis10 --tmp-dir "$WORK/tmp" || die "step 5 failed"
NPNG=$(find "$FIGURES" -name '*.png' | wc -l)
[ "$NPNG" -gt 0 ] || die "no figures were written to $FIGURES"

step "finished"
echo "Figures   : $FIGURES ($NPNG PNG files)"
echo "Case list : $FINAL"
echo "Scores    : ${FINAL%.json}.csv"
