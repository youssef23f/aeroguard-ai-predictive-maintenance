from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class PathsConfig:
    base_dir: Path = BASE_DIR
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    test_file: Path = BASE_DIR / "data" / "raw" / "test_FD004.txt"
    rul_file: Path = BASE_DIR / "data" / "raw" / "RUL_FD004.txt"
    bundle_path: Path = BASE_DIR / "notebooks" / "artifacts" / "lgb_aeroguard_bundle.joblib"
    mlflow_db_uri: str = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    reports_dir: Path = BASE_DIR / "reports"

@dataclass(frozen=True)
class ModelConfig:
    dataset: str = "FD004"
    experiment_name: str = "AeroGuard_AI_FD004"
    best_run_name: str = "lgbm_roll_5_10"
    n_regimes: int = 6
    rolling_windows: tuple[int, int] = (5, 10)
    rul_clip: int = 125
    critical_rul_threshold: float = 30.0
    op_cols: tuple[str, str, str] = ("op_setting_1", "op_setting_2", "op_setting_3")
    drop_from_x: tuple[str, ...] = (
        "unit_id",
        "cycle",
        "RUL",
        "regime",
        "op_setting_1",
        "op_setting_2",
        "op_setting_3",
    )

PATHS = PathsConfig()
MODEL_CFG = ModelConfig()

COL_NAMES = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)