import argparse
import shutil
import pickle
import numpy as np
import zipfile
import tarfile
from pathlib import Path
from chumpy import Ch

def init_sources():
    """
    Every possible model classification location we may fill.
    """
    return {
        "smpl": {      
            "male": None,
            "female": None,
            "neutral": None,
        },
        "smplx": {      # smplx_lockedhead_20230207.zip (NPZ) and/or smplx_locked_head.tar.bz2 (PKL+NPZ)
            "male_pkl": None,
            "male_npz": None,
            "female_pkl": None,
            "female_npz": None,
            "neutral_pkl": None,
            "neutral_npz": None,
        },
        "smplh": {
            # smplx.zip → smplx/smplh/SMPLH_{MALE,FEMALE}.pkl (16 betas, no neutral)
            "male_pkl": None,
            "female_pkl": None,
            # smplh_300.zip → smplh/SMPLH_{MALE,FEMALE,NEUTRAL}.npz (300 betas, includes neutral)
            "male_npz": None,
            "female_npz": None,
            "neutral_npz": None,
        },
        "mano": {
            "left": None,
            "right": None,
        },
        "merge_candidates": {  # body models from smplh.tar.xz, to merge with MANO
            "male_body": None,
            "female_body": None,
            "neutral_body": None,
        }
    }

def extract_archive(archive_path: Path, extract_root: Path) -> Path:
    """
    Extract zip/tar/tar.bz2 files.
    Returns the directory path where files are extracted.
    """
    target = extract_root / archive_path.stem
    if target.exists():
        return target

    target.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {archive_path.name} ...")

    suffix = archive_path.suffix.lower()

    if suffix == ".zip":
        with zipfile.ZipFile(archive_path, 'r') as z:
            z.extractall(target)
    elif suffix in (".gz", ".xz", ".bz2") or archive_path.name.endswith(".tar.bz2") or archive_path.name.endswith(".tar.xz"):
        with tarfile.open(archive_path, 'r:*') as t:
            t.extractall(target)
    else:
        print(f"[WARN] Unsupported archive format: {archive_path.name}\n Skipping extraction.")
        return target

    return target

def detect_models(extract_root: Path, sources: dict):
    """
    Walk all extracted directories and classify paths
    without ever letting smplh.tar overwrite canonical SMPLH.
    """
    for path in extract_root.glob("**/*"):
        if not path.is_file():
            continue

        rel = path.relative_to(extract_root).as_posix().lower()

        # SMPL Base
        if rel.endswith("basicmodel_m_lbs_10_207_0_v1.1.0.pkl"):
            sources["smpl"]["male"] = path
            continue
        if rel.endswith("basicmodel_f_lbs_10_207_0_v1.1.0.pkl"):
            sources["smpl"]["female"] = path
            continue
        if rel.endswith("basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"):
            sources["smpl"]["neutral"] = path
            continue

        # SMPLX TAR (full, ships both .pkl and .npz per gender)
        if (
            (rel.endswith("model.pkl") or rel.endswith("model.npz"))
            and "smplx_locked_head" in rel
            and any(g in rel for g in ("/male/", "/female/", "/neutral/"))
        ):
            # assign by gender + extension
            if "/male/" in rel:
                if rel.endswith("model.pkl"): sources["smplx"]["male_pkl"] = path
                if rel.endswith("model.npz"): sources["smplx"]["male_npz"] = path

            elif "/female/" in rel:
                if rel.endswith("model.pkl"): sources["smplx"]["female_pkl"] = path
                if rel.endswith("model.npz"): sources["smplx"]["female_npz"] = path

            elif "/neutral/" in rel:
                if rel.endswith("model.pkl"): sources["smplx"]["neutral_pkl"] = path
                if rel.endswith("model.npz"): sources["smplx"]["neutral_npz"] = path

            continue

        # SMPLX NPZ-only (zip)
        if "models_lockedhead/smplx" in rel and rel.endswith(".npz"):
            # split on "_" rather than substring-match — "male" is a
            # substring of "female", so "if 'male' in fname" would
            # misclassify SMPLX_FEMALE.npz as the male model.
            gender = path.stem.split("_")[-1].lower()
            if gender in ("male", "female", "neutral"):
                sources["smplx"][f"{gender}_npz"] = path
            continue

        # SMPLH — pre-merged PKL from smplx.zip (male/female only, 16 betas)
        if "smplx/smplh" in rel and rel.endswith(".pkl") and path.name.upper().startswith("SMPLH_"):
            fname = path.name.lower()
            if "smplh_male" in fname:
                sources["smplh"]["male_pkl"] = path
            elif "smplh_female" in fname:
                sources["smplh"]["female_pkl"] = path
            continue

        # SMPLH — 300-beta NPZ release from smplh_300.zip (male/female/neutral)
        if rel.endswith(".npz") and path.name.upper() in ("SMPLH_MALE.NPZ", "SMPLH_FEMALE.NPZ", "SMPLH_NEUTRAL.NPZ"):
            gender = path.stem.split("_")[1].lower()
            sources["smplh"][f"{gender}_npz"] = path
            continue

        # SMPLH TAR BODY MODELS (for MERGE ONLY)
        if "smplh" in rel and rel.endswith("model.npz"):
            gender = None
            if "/male/" in rel: gender = "male_body"
            elif "/female/" in rel: gender = "female_body"
            elif "/neutral/" in rel: gender = "neutral_body"
            if gender:
                sources["merge_candidates"][gender] = path
            continue

        # MANO
        if "mano_v1_2/models/mano_left.pkl" in rel:
            sources["mano"]["left"] = path
            continue
        if "mano_v1_2/models/mano_right.pkl" in rel:
            sources["mano"]["right"] = path
            continue

    return sources

def load_model(path):
    """Load pickle or NPZ uniformly."""
    ext = path.suffix.lower()
    if ext == ".npz":
        npz = np.load(path, allow_pickle=True)
        return {k: npz[k] for k in npz.files}
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")

CONVERSION_FAILURES = []

def sanitize(data):
    """Clean SMPL-family metadata."""
    out = {}

    for k, v in data.items():
        # Stray key some NPZ sources save alongside their real arrays; not
        # model data, and it collides with the allow_pickle=True we pass
        # explicitly to np.savez_compressed.
        if k == "allow_pickle":
            continue

        if isinstance(v, Ch):
            v = v.r

        # Always densify: scipy sparse matrices (e.g. MANO's J_regressor)
        # pickle fine, but np.savez round-trips them as a 0-d object array
        # that smplx's own loader (utils.to_np) can't recognize as sparse —
        # so the .npz output would silently be unusable. Keeping pkl/npz
        # consistent is simpler than making sparsity format-dependent.
        if "csc_matrix" in str(type(v)):
            out[k] = v.toarray().astype(np.float32)
            continue
        if isinstance(v, np.ndarray):
            if np.issubdtype(v.dtype, np.number):
                if v.dtype.kind == "f":
                    out[k] = v.astype(np.float32)
                else:
                    out[k] = v.astype(np.int32)
            else:
                out[k] = v
            continue
        if isinstance(v, (float, np.floating)):
            out[k] = np.float32(v)
            continue
        if isinstance(v, (int, np.integer)):
            out[k] = np.int32(v)
            continue
        if isinstance(v, list) and all(isinstance(x,(int,float)) for x in v):
            out[k] = np.array(v, dtype=np.float32)
            continue
        out[k] = v
    return out

def save_model(obj, outpath, save_npz):
    outpath.parent.mkdir(parents=True, exist_ok=True)
    if save_npz:
        # allow_pickle=True is required: some sources (e.g. the SMPL-X NPZ
        # release) include 0-d object arrays like joint2num/part2num that
        # np.savez_compressed can't serialize otherwise.
        np.savez_compressed(outpath, allow_pickle=True, **obj)
    else:
        with open(outpath, "wb") as f:
            pickle.dump(obj, f)
    print(f"  ✓ Saved → {outpath}")

def write_variants(data, out_dir, base_name, args, force_both=False):
    """Save a sanitized model dict as .pkl and/or .npz, per --format.

    force_both overrides --format to always write both, regardless of what
    the user passed — used for SMPL-X, since the official model layout
    (https://github.com/vchoutas/smplx) always ships both extensions and
    downstream tools may hardcode either one.
    """
    if force_both or args.format in ("pkl", "both"):
        save_model(data, out_dir / f"{base_name}.pkl", save_npz=False)
    if force_both or args.format in ("npz", "both"):
        save_model(data, out_dir / f"{base_name}.npz", save_npz=True)

def merge_mano_smplh(smplh_body_path, mano_left, mano_right, out_dir, base_name, args):
    """Merge MANO hands into SMPLH body model and save."""
    print(f"   → Merging MANO+SMPLH: {base_name}")

    body = sanitize(load_model(smplh_body_path))
    left = sanitize(load_model(mano_left))
    right = sanitize(load_model(mano_right))

    # drop any old hand keys
    for k in list(body.keys()):
        if k.startswith(("hands_components","hands_coeffs","hands_mean")):
            del body[k]

    # merge new ones
    body["hands_componentsl"] = left["hands_components"]
    body["hands_componentsr"] = right["hands_components"]
    body["hands_coeffsl"] = left["hands_coeffs"]
    body["hands_coeffsr"] = right["hands_coeffs"]
    body["hands_meanl"] = left["hands_mean"]
    body["hands_meanr"] = right["hands_mean"]

    write_variants(body, out_dir, base_name, args)

def write_smpl_models(sources, out_root, args):
    """Write canonical SMPL if found."""
    smpl = sources["smpl"]
    main_dir = out_root/"smpl"

    found_any = False
    for gender, path in smpl.items():
        if path is None:
            continue
        found_any = True
        try:
            data = sanitize(load_model(path))
            write_variants(data, main_dir, f"SMPL_{gender.upper()}", args)
        except Exception as e:
            print(f"  ✗ FAILED → smpl/{gender}: {e}")
            CONVERSION_FAILURES.append(f"smpl/{gender}")

    if not found_any:
        print("[WARN] No SMPL models detected — skipping. Check SMPL_python_v.1.1.0.zip is in your zips/ folder.")

def write_smplx_models(sources, out_root, args):
    """Write canonical SMPLX models (male/female/neutral).

    Source can be the NPZ-only zip, the PKL+NPZ tar, or both — either way
    each gender is loaded once (preferring PKL if both are present) and
    re-saved per --format, so a single source is always enough.
    """
    smplx = sources["smplx"]
    main_dir = out_root/"smplx"

    found_any = False
    for gender in ("male", "female", "neutral"):
        path = smplx.get(f"{gender}_pkl") or smplx.get(f"{gender}_npz")
        if path is None:
            continue
        found_any = True
        try:
            d = sanitize(load_model(path))
            # Always write both extensions for SMPL-X, regardless of --format:
            # the official release ships both, and downstream tools (e.g. the
            # smplx package's own SMPLX class) default to reading .npz while
            # others expect .pkl, so both need to exist unconditionally.
            write_variants(d, main_dir, f"SMPLX_{gender.upper()}", args, force_both=True)
        except Exception as e:
            print(f"  ✗ FAILED → smplx/{gender}: {e}")
            CONVERSION_FAILURES.append(f"smplx/{gender}")

    if not found_any:
        print("[WARN] No SMPL-X models detected — skipping. Check smplx_lockedhead_20230207.zip "
              "(or smplx_locked_head.tar.bz2) is in your zips/ folder.")

def write_smplh_models(sources, out_root, args):
    """Write canonical SMPLH models.

    Prefers the 300-beta NPZ release (smplh_300.zip) since it's the only
    source that includes neutral; falls back to the smplx.zip PKL release
    (male/female only, 16 betas) for any gender the NPZ release didn't cover.
    """
    smplh = sources["smplh"]
    main_dir = out_root/"smplh"

    found_any = False
    for gender in ("male", "female", "neutral"):
        path = smplh.get(f"{gender}_npz") or smplh.get(f"{gender}_pkl")
        if path is None:
            continue
        found_any = True
        try:
            d = sanitize(load_model(path))
            write_variants(d, main_dir, f"SMPLH_{gender.upper()}", args)
        except Exception as e:
            print(f"  ✗ FAILED → smplh/{gender}: {e}")
            CONVERSION_FAILURES.append(f"smplh/{gender}")

    if not found_any:
        print("[WARN] No SMPL+H models detected — skipping. Check smplh_300.zip is in your zips/ folder.")
    elif smplh.get("neutral_npz") is None:
        print("[INFO] No SMPL+H neutral model found — download smplh_300.zip for a neutral model.")

def write_mano(sources, out_root, args):
    """Save only MANO_LEFT / MANO_RIGHT."""
    mano = sources["mano"]
    main_dir = out_root/"mano"

    found_any = False
    for tag in ("left", "right"):
        path = mano[tag]
        if path is None:
            continue
        found_any = True
        try:
            d = sanitize(load_model(path))
            write_variants(d, main_dir, f"MANO_{tag.upper()}", args)
        except Exception as e:
            print(f"  ✗ FAILED → mano/{tag}: {e}")
            CONVERSION_FAILURES.append(f"mano/{tag}")

    if not found_any:
        print("[WARN] No MANO models detected — skipping. Check mano_v1_2.zip is in your zips/ folder.")

def write_smplh_amass_native(sources, out_root, args):
    """Write the raw (un-merged) 16-beta SMPL+H body from smplh.tar.xz.

    This is for AMASS-native loaders like human_body_prior's BodyModel,
    which reads v_template/f/shapedirs/J_regressor/posedirs/kintree_table/
    weights directly and handles hand pose as raw axis-angle — it has no
    concept of MANO's PCA hand components and doesn't need them merged in.
    Only .npz is written, matching BodyModel's own bm_fname.endswith('.npz')
    requirement, and it's placed at smplh/<gender>/model.npz to match the
    path AMASS tutorials expect when support_dir points at body_models/.

    Independent of MANO — unlike perform_merge() below, which produces the
    smplx-package-compatible merged variant and does need MANO.
    """
    body = sources["merge_candidates"]

    if not any([body["male_body"], body["female_body"], body["neutral_body"]]):
        return  # smplh.tar.xz wasn't downloaded — optional, nothing to do

    print("\n=== WRITING AMASS-NATIVE SMPLH (16-beta, un-merged) ===")

    mapping = {
        "male_body":    "male",
        "female_body":  "female",
        "neutral_body": "neutral",
    }

    for key, body_path in body.items():
        if body_path is None:
            continue
        gender = mapping[key]
        try:
            d = sanitize(load_model(body_path))
            save_model(d, out_root / "smplh" / gender / "model.npz", save_npz=True)
        except Exception as e:
            print(f"  ✗ FAILED → smplh/{gender}/model.npz: {e}")
            CONVERSION_FAILURES.append(f"smplh/{gender}/model.npz")

def perform_merge(sources, out_root, args):
    """Merge SMPLH body from smplh.tar.xz + MANO from mano_v1_2, if both are present.

    Runs automatically whenever smplh.tar.xz was included in zips/ — it's the
    only optional piece here, since MANO is already required for everything
    else. Produces the 16-beta, AMASS-compatible SMPLH variant, kept separate
    from smplh/ (which holds the 300-beta smplh_300.zip release) since the
    two shape spaces aren't interchangeable.
    """
    body = sources["merge_candidates"]
    mano = sources["mano"]

    if not any([body["male_body"], body["female_body"], body["neutral_body"]]):
        return  # smplh.tar.xz wasn't downloaded — optional, nothing to do

    if not (mano["left"] and mano["right"]):
        print("[INFO] smplh.tar.xz found but mano_v1_2.zip wasn't — skipping AMASS-compatible SMPLH merge.")
        return

    print("\n=== MERGING SMPLH + MANO (16-beta, AMASS-compatible) ===")

    merged_dir = out_root / "smplh" / "amass_16betas"

    mapping = {
        "male_body":    "male",
        "female_body":  "female",
        "neutral_body": "neutral",
    }

    for key, body_path in body.items():
        if body_path is None:
            continue
        gender = mapping[key]
        try:
            merge_mano_smplh(
                smplh_body_path=body_path,
                mano_left=mano["left"],
                mano_right=mano["right"],
                out_dir=merged_dir,
                base_name=f"SMPLH_{gender.upper()}",
                args=args,
            )
        except Exception as e:
            print(f"  ✗ FAILED → smplh/amass_16betas/{gender}: {e}")
            CONVERSION_FAILURES.append(f"smplh/amass_16betas/{gender}")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zips_path", type=str, default="zips",
                        help="Folder containing downloaded model zips/tars")
    parser.add_argument("--output_path", type=str, default="body_models")
    parser.add_argument("--format", choices=["pkl", "npz", "both"], default="both",
                        help="Output format(s) to save each model as (default: both)")
    parser.add_argument("--clean", action="store_true",
                        help="Delete any previously-extracted archives and re-extract from scratch")

    args = parser.parse_args()

    zips_dir = Path(args.zips_path)
    out_root = Path(args.output_path)
    extract_root = zips_dir/"_unpacked"

    if not zips_dir.exists() or not any(p.is_file() for p in zips_dir.iterdir()):
        print(f"[ERROR] No archives found in {zips_dir}/. Download the zip/tar files listed in the "
              f"README and place them there before running this script.")
        raise SystemExit(1)

    if args.clean and extract_root.exists():
        shutil.rmtree(extract_root)
    extract_root.mkdir(parents=True, exist_ok=True)

    print("\n=== SMPL FAMILY CONVERSION ===\n")

    for arch in sorted(zips_dir.iterdir()):
        if arch.is_file():
            extract_archive(arch, extract_root)

    sources = init_sources()
    detect_models(extract_root, sources)

    print("\n=== DETECTED SOURCES ===")
    for k, v in sources.items():
        print(f"[{k}]")
        for kk, vv in v.items():
            if kk=="all": continue
            print(f"  {kk}: {vv}")
        print()

    write_smpl_models(sources, out_root, args)
    write_smplx_models(sources, out_root, args)
    write_smplh_models(sources, out_root, args)
    write_mano(sources, out_root, args)

    # Both of these run automatically whenever smplh.tar.xz was found in
    # zips/; no-op otherwise. The native writer only needs smplh.tar.xz;
    # the merge additionally needs MANO.
    write_smplh_amass_native(sources, out_root, args)
    perform_merge(sources, out_root, args)

    print("\n=== DONE ===")
    print(f"Models written to: {out_root}")

    if CONVERSION_FAILURES:
        print(f"\n[WARN] {len(CONVERSION_FAILURES)} model(s) failed to convert:")
        for label in CONVERSION_FAILURES:
            print(f"  - {label}")
        raise SystemExit(1)