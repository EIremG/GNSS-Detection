from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
JAMMERTEST_ROOT = Path(__file__).resolve().parents[1]

MODEL_READY_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"
REPORTS_DIR = PROJECT_ROOT / "reports"

GROUP_A_FILE = MODEL_READY_DIR / "group_A_18_features.csv"
GROUP_B_FILE = MODEL_READY_DIR / "group_B_14_features.csv"
LOSO_FILE = REPORTS_DIR / "loso_fold_membership.csv"

CLASS_NAMES = [
    "JAMMING",
    "SPOOFING",
    "JAMMING+SPOOFING",
]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

GROUP_A_FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "antPower_01", "antPower_02",
    "jamInd_01", "jamInd_02",
    "jammingState_01", "jammingState_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02",
]

GROUP_B_FEATURES = [
    feature for feature in GROUP_A_FEATURES
    if feature not in {
        "antPower_01", "antPower_02",
        "jammingState_01", "jammingState_02",
    }
]

METADATA_COLUMNS = [
    "scenario",
    "class",
    "category",
    "real_time",
    "source_record_index",
    "source_file",
    "length",
]

RANDOM_SEED = 42
N_LOSO_FOLDS = 18
