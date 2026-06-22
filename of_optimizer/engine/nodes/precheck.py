import shutil
import uuid
from pathlib import Path
from of_optimizer.engine.state import OptimizationState


def precheck_node(state: OptimizationState) -> OptimizationState:
    """Phase 0: Validate case structure, backup config, initialize run."""
    case_dir = Path(state["case_path"])

    # Accept 0.orig as fallback for decomposed cases
    zero_dir = case_dir / "0"
    zero_orig = case_dir / "0.orig"
    if not zero_dir.exists() and zero_orig.exists():
        try:
            zero_dir.symlink_to(zero_orig, target_is_directory=True)
        except OSError:
            import shutil as _shutil
            _shutil.copytree(str(zero_orig), str(zero_dir), dirs_exist_ok=True)

    required = ["system", "constant", "0"]
    missing = [d for d in required if not (case_dir / d).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required directories in case: {missing}")

    ctrl_dict = case_dir / "system" / "controlDict"
    if ctrl_dict.exists():
        content = ctrl_dict.read_text()
        if "chtMultiRegionSimpleFoam" not in content:
            state["solver"] = "unknown"
    else:
        raise FileNotFoundError("system/controlDict not found")

    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    backup_dir = optimize_dir / "backups" / "000_original"
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True)
        for subdir in ["system"]:
            src = case_dir / subdir
            if src.exists():
                shutil.copytree(src, backup_dir / subdir, dirs_exist_ok=True)

    state["phase"] = "mesh"
    state["metrics"] = {}
    state["analysis_results"] = {}
    state["pending_confirmations"] = []

    return state
