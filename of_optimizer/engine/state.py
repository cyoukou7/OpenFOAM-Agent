from typing import TypedDict


class OptimizationState(TypedDict):
    case_path: str
    solver: str
    phase: str
    seq: int
    max_iter: int
    confirm: bool
    metrics: dict
    pending_confirmations: list[dict]
    analysis_results: dict
    completed: bool
