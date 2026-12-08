"""Project path helpers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_FEATURES = ROOT / "data" / "features"
DATA_IMS = ROOT / "data" / "ims"
DATA_XJTU = ROOT / "data" / "xjtu"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
METADATA_CSV = ROOT / "metadata.csv"
IMS_MANIFEST_CSV = DATA_IMS / "manifest.csv"
IMS_EPISODES_DIR = DATA_IMS / "episodes"
XJTU_EPISODES_DIR = DATA_XJTU / "episodes"

LABELS = ["healthy", "inner_race", "outer_race", "ball_fault"]
SAMPLE_RATE_HZ = 48_000
IMS_SAMPLE_RATE_HZ = 20_000
XJTU_SAMPLE_RATE_HZ = 25_600
YAMNET_SAMPLE_RATE_HZ = 16_000
FRAME_SECONDS = 0.96
HOP_SECONDS = 0.48
IMS_RPM = 2000.0
