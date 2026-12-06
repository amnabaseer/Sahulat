"""Dataset loading and validation helpers for Sahulat AI.

Loads the three core CSV datasets (services, providers, provider_availability)
and supports optional Excel lookup loading with openpyxl without modifying
original data files.
"""

from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "data"

REQUIRED_COLUMNS = {
    "services": [
        "service_id",
        "category",
        "service_name",
        "min_price_pkr",
        "max_price_pkr",
    ],
    "providers": [
        "provider_id",
        "provider_name",
        "service_id",
        "category",
        "areas_served",
        "rating_avg",
        "years_experience",
        "verified",
        "joined_date",
    ],
    "provider_availability": [
        "provider_id",
        "date",
        "slot",
    ],
}


class DataLoadError(Exception):
    """Raised when a required dataset file is missing, unreadable, or invalid."""


def _validate_dataframe(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Validate that required columns exist and the dataframe is not empty."""
    required = REQUIRED_COLUMNS[dataset_name]
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise DataLoadError(
            f"Dataset '{dataset_name}' is missing required columns: {', '.join(missing_cols)}"
        )
    if df.empty:
        raise DataLoadError(f"Dataset '{dataset_name}' contains no records.")
    return df


def _load_csv_dataset(file_path: Path, dataset_name: str) -> pd.DataFrame:
    """Load and validate a single CSV dataset from disk."""
    if not file_path.exists():
        raise DataLoadError(
            f"Required dataset file not found: {file_path.name}. Please ensure it exists in the data folder."
        )
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise DataLoadError(f"Could not read '{file_path.name}': {exc}") from exc

    return _validate_dataframe(df, dataset_name)


def load_services(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and clean services.csv."""
    folder = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    df = _load_csv_dataset(folder / "services.csv", "services").copy()

    df["service_id"] = df["service_id"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["service_name"] = df["service_name"].astype(str).str.strip()
    df["min_price_pkr"] = pd.to_numeric(df["min_price_pkr"], errors="coerce")
    df["max_price_pkr"] = pd.to_numeric(df["max_price_pkr"], errors="coerce")
    df = df.dropna(subset=["service_id", "service_name"])
    return df


def load_providers(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and clean providers.csv."""
    folder = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    df = _load_csv_dataset(folder / "providers.csv", "providers").copy()

    df["provider_id"] = df["provider_id"].astype(str).str.strip()
    df["provider_name"] = df["provider_name"].astype(str).str.strip()
    df["service_id"] = df["service_id"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["areas_served"] = df["areas_served"].fillna("").astype(str).str.strip()
    df["rating_avg"] = pd.to_numeric(df["rating_avg"], errors="coerce").fillna(0.0)
    df["years_experience"] = (
        pd.to_numeric(df["years_experience"], errors="coerce").fillna(0).astype(int)
    )
    df["verified"] = df["verified"].astype(bool)
    df = df.dropna(subset=["provider_id", "provider_name", "service_id"])
    return df


def load_availability(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load and clean provider_availability.csv."""
    folder = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    df = _load_csv_dataset(folder / "provider_availability.csv", "provider_availability").copy()

    df["provider_id"] = df["provider_id"].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.strip()
    df["slot"] = df["slot"].astype(str).str.strip()
    df = df.dropna(subset=["provider_id", "date", "slot"])
    return df


def load_core_datasets(data_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load all three core datasets together."""
    return {
        "services": load_services(data_dir),
        "providers": load_providers(data_dir),
        "availability": load_availability(data_dir),
    }


def load_bookings_lookup(data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load optional bookings_lookup.xlsx using openpyxl if available.

    Returns None when the optional file is missing instead of failing.
    """
    folder = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    excel_path = folder / "bookings_lookup.xlsx"
    if not excel_path.exists():
        return None
    try:
        return pd.read_excel(excel_path, sheet_name=0, engine="openpyxl")
    except Exception as exc:
        raise DataLoadError(f"Could not read '{excel_path.name}': {exc}") from exc


def get_all_areas(data_dir: Optional[Path] = None) -> List[str]:
    """Return sorted unique areas served across all providers."""
    providers_df = load_providers(data_dir)
    areas = set()
    for raw_areas in providers_df["areas_served"]:
        for area in str(raw_areas).split(";"):
            cleaned = area.strip()
            if cleaned:
                areas.add(cleaned)
    return sorted(areas)


def get_available_dates(data_dir: Optional[Path] = None) -> List[str]:
    """Return sorted unique dates present in provider_availability.csv."""
    availability_df = load_availability(data_dir)
    return sorted(availability_df["date"].unique().tolist())


def get_all_services(data_dir: Optional[Path] = None) -> List[str]:
    """Return sorted service names from services.csv."""
    services_df = load_services(data_dir)
    return services_df["service_name"].tolist()

