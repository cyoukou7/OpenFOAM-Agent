import subprocess
import shlex
from pathlib import Path
from typing import Optional

# ── auto-detect OpenFOAM bashrc ──────────────────────────────────────────────

_OF_BASHRC_CANDIDATES = [
    # foam-installed locations (Ubuntu/Debian packages)
    "/usr/lib/openfoam/openfoam2412/etc/bashrc",
    "/usr/lib/openfoam/openfoam2312/etc/bashrc",
    "/usr/lib/openfoam/openfoam2212/etc/bashrc",
    "/usr/lib/openfoam/openfoam2112/etc/bashrc",
    "/usr/lib/openfoam/openfoam2012/etc/bashrc",
    "/usr/lib/openfoam/openfoam1912/etc/bashrc",
    # ThirdParty / custom installs
    "/opt/openfoam2412/etc/bashrc",
    "/opt/openfoam2312/etc/bashrc",
    "/opt/openfoam2212/etc/bashrc",
    "/opt/openfoam2112/etc/bashrc",
    "/opt/openfoam2012/etc/bashrc",
    "/opt/openfoam1912/etc/bashrc",
    # openfoam.com default install
    "/opt/OpenFOAM/OpenFOAM-12/etc/bashrc",
    "/opt/OpenFOAM/OpenFOAM-11/etc/bashrc",
    "/opt/OpenFOAM/OpenFOAM-10/etc/bashrc",
    # openfoam.org default install
    "/opt/openfoam12/etc/bashrc",
    "/opt/openfoam11/etc/bashrc",
    "/opt/openfoam10/etc/bashrc",
]

_OPENFOAM_BASHRC: Optional[str] = None


def _detect_openfoam_bashrc() -> Optional[str]:
    """Return the path to the first existing OpenFOAM bashrc."""
    for path in _OF_BASHRC_CANDIDATES:
        p = Path(path)
        if p.is_file():
            return str(p.resolve())
    return None


def run_openfoam(
    command: str,
    args: Optional[list[str]] = None,
    timeout: int = 120,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Run an OpenFOAM command with the OpenFOAM environment sourced.

    Parameters
    ----------
    command : str
        OpenFOAM executable (e.g. ``checkMesh``, ``chtMultiRegionSimpleFoam``).
    args : list[str] | None
        Additional arguments passed to the command.
    timeout : int
        Timeout in seconds (default 120).
    capture_output : bool
        Whether to capture stdout/stderr (default True).

    Returns
    -------
    subprocess.CompletedProcess
    """
    global _OPENFOAM_BASHRC
    if _OPENFOAM_BASHRC is None:
        _OPENFOAM_BASHRC = _detect_openfoam_bashrc()

    cmd_parts = [command]
    if args:
        cmd_parts.extend(args)

    # Build a shell command that sources bashrc then runs the target.
    # Using a login shell (bash -l -c) is another option, but sourcing
    # bashrc explicitly is more predictable.
    if _OPENFOAM_BASHRC:
        shell_cmd = f"source {_OPENFOAM_BASHRC} && {shlex.join(cmd_parts)}"
    else:
        shell_cmd = shlex.join(cmd_parts)

    return subprocess.run(
        ["bash", "-c", shell_cmd],
        capture_output=capture_output,
        text=True,
        timeout=timeout,
    )


def find_openfoam() -> Optional[str]:
    """Return the detected OpenFOAM bashrc path, or None."""
    return _detect_openfoam_bashrc()


def run_script(
    case_path: str,
    script_name: str,
    timeout: int = 3600,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Run an Allrun-family script inside the case directory.

    Executes ``./{script_name}`` from within *case_path*, with the
    OpenFOAM environment already sourced.  Typical values for
    *script_name*: ``Allrun``, ``Allrun.preonly``, ``Allrun.solver``,
    ``Allclean``.

    Parameters
    ----------
    case_path : str
        Absolute path to the OpenFOAM case.
    script_name : str
        Script to execute (must be executable and present in case_path).
    timeout : int
        Timeout in seconds (default 3600).
    capture_output : bool
        Whether to capture stdout/stderr.

    Returns
    -------
    subprocess.CompletedProcess
    """
    global _OPENFOAM_BASHRC
    if _OPENFOAM_BASHRC is None:
        _OPENFOAM_BASHRC = _detect_openfoam_bashrc()

    case_dir = shlex.quote(str(Path(case_path).resolve()))
    script = shlex.quote(script_name)
    if _OPENFOAM_BASHRC:
        shell_cmd = (
            f"source {_OPENFOAM_BASHRC} && "
            f"cd {case_dir} && "
            f"./{script}"
        )
    else:
        shell_cmd = f"cd {case_dir} && ./{script}"

    return subprocess.run(
        ["bash", "-c", shell_cmd],
        capture_output=capture_output,
        text=True,
        timeout=timeout,
    )
