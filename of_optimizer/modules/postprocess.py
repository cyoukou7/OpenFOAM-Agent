import re


def extract_residuals(log_text: str) -> dict[str, list[float]]:
    """Extract per-variable per-time-step final residuals from solver log."""
    residuals: dict[str, list[float]] = {}
    for line in log_text.split("\n"):
        m = re.search(r"Solving for (\S+),.*Final residual = ([\d.e+\-]+)", line)
        if m:
            var = m.group(1)
            val = float(m.group(2))
            residuals.setdefault(var, []).append(val)
    return residuals


def extract_continuity(log_text: str) -> list[float]:
    """Extract global continuity errors from solver log."""
    errors = []
    for line in log_text.split("\n"):
        m = re.search(r"Continuity error.*global = ([\d.e+\-]+)", line)
        if m:
            errors.append(float(m.group(1)))
    return errors
