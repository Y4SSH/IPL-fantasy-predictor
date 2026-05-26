import subprocess
import sys
import datetime
import os


def log(msg):
    ts = datetime.datetime.utcnow().isoformat()
    print(f"[{ts}] {msg}")


def run_cmd(cmd, cwd=None, timeout=None):
    log(f"RUN: {cmd}")
    p = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    log(f"EXIT {p.returncode}")
    if p.stdout:
        print(p.stdout)
    if p.stderr:
        print(p.stderr, file=sys.stderr)
    return p.returncode


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log(f"Project root: {root}")

    # 1) Import sanity
    try:
        log("Import sanity check (import src)")
        import src  # type: ignore
        log("Import OK")
    except Exception as e:
        print("Import failed:", e, file=sys.stderr)

    # 2) Run tests
    rc = run_cmd(f"{sys.executable} -m pytest -q", cwd=root, timeout=300)
    if rc != 0:
        log("Tests failed or non-zero exit; continuing to pipeline steps")

    # 3) Ingest canonical data
    log("Ingest canonical data (build_all_matches)")
    run_cmd(f"{sys.executable} -c \"from src.processing.data_pipeline import build_all_matches; build_all_matches()\"", cwd=root, timeout=300)

    # 4) Build engineered features
    log("Build engineered features")
    run_cmd(f"{sys.executable} -c \"from src.processing.feature_factory import build_engineered_features; build_engineered_features()\"", cwd=root, timeout=300)

    # 5) Train quantile models
    log("Train quantile models")
    run_cmd(f"{sys.executable} -c \"from src.models.train import train_quantile_models; train_quantile_models()\"", cwd=root, timeout=600)

    # 6) Generate SHAP (best-effort)
    log("Generate SHAP artifacts (best-effort)")
    run_cmd(f"{sys.executable} -c \"from src.explainability.generate_shap import generate_shap; generate_shap()\"", cwd=root, timeout=600)

    log("Pipeline finished")


if __name__ == '__main__':
    main()
