"""Core Python booking tools for Sahulat AI.

Provides deterministic, dataset-grounded tools for:
- Normalizing English, Roman Urdu, and Urdu service/area expressions
- Searching matching service providers
- Checking real provider slot availability
- Recommending ranked available providers
- Saving explicitly approved demo booking requests to JSON
- Reading saved booking history safely
"""

from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional
import uuid

from utils.data_loader import (
    BASE_DIR,
    DataLoadError,
    get_available_dates,
    load_availability,
    load_providers,
    load_services,
)


DEFAULT_STORAGE_PATH = BASE_DIR / "storage" / "booking_history.json"

# Maps common English, Roman Urdu, and Urdu terms to exact service_name values in services.csv
SERVICE_ALIASES: Dict[str, str] = {
    # AC Repair (S001)
    "ac": "AC Repair",
    "ac repair": "AC Repair",
    "ac service": "AC Repair",
    "ac theek": "AC Repair",
    "ac kharab": "AC Repair",
    "ac mechanic": "AC Repair",
    "air conditioner": "AC Repair",
    "air conditioning": "AC Repair",
    "cooling": "AC Repair",
    "اے سی": "AC Repair",
    "اے سی ریپیئر": "AC Repair",
    # Electrician (S002)
    "electrician": "Electrician",
    "electrition": "Electrician",
    "electric": "Electrician",
    "bijli": "Electrician",
    "bijli wala": "Electrician",
    "bijli ka kaam": "Electrician",
    "bijli mistri": "Electrician",
    "wiring": "Electrician",
    "breaker": "Electrician",
    "ups": "Electrician",
    "barqi": "Electrician",
    "الیکٹریشن": "Electrician",
    "بجلی": "Electrician",
    # Plumber (S003)
    "plumber": "Plumber",
    "plamber": "Plumber",
    "plumbing": "Plumber",
    "nal": "Plumber",
    "nalka": "Plumber",
    "pipe": "Plumber",
    "pani": "Plumber",
    "leakage": "Plumber",
    "motor": "Plumber",
    "geyser": "Plumber",
    "پلمبر": "Plumber",
    "نلکا": "Plumber",
    # Deep Cleaning (S004)
    "deep cleaning": "Deep Cleaning",
    "cleaning": "Deep Cleaning",
    "clean": "Deep Cleaning",
    "safai": "Deep Cleaning",
    "ghar ki safai": "Deep Cleaning",
    "sofa cleaning": "Deep Cleaning",
    "house cleaning": "Deep Cleaning",
    "صفائی": "Deep Cleaning",
    # Carpenter (S005)
    "carpenter": "Carpenter",
    "woodwork": "Carpenter",
    "wood": "Carpenter",
    "furniture": "Carpenter",
    "darwaza": "Carpenter",
    "barhai": "Carpenter",
    "lakri": "Carpenter",
    "lakri ka kaam": "Carpenter",
    "بڑھئی": "Carpenter",
    "لکڑی": "Carpenter",
    # Pest Control (S006)
    "pest control": "Pest Control",
    "pest": "Pest Control",
    "spray": "Pest Control",
    "keeday": "Pest Control",
    "keere": "Pest Control",
    "cockroach": "Pest Control",
    "termite": "Pest Control",
    "deemak": "Pest Control",
    "کیڑے": "Pest Control",
    # GP Consultation (S007)
    "gp consultation": "GP Consultation",
    "gp": "GP Consultation",
    "doctor": "GP Consultation",
    "physician": "GP Consultation",
    "bukhar": "GP Consultation",
    "tabiyat": "GP Consultation",
    "dawai": "GP Consultation",
    "ڈاکٹر": "GP Consultation",
    # Lab Test at Home (S008)
    "lab test at home": "Lab Test at Home",
    "lab test": "Lab Test at Home",
    "blood test": "Lab Test at Home",
    "test": "Lab Test at Home",
    "lab": "Lab Test at Home",
    "لیب ٹیسٹ": "Lab Test at Home",
    # Physiotherapy Session (S009)
    "physiotherapy session": "Physiotherapy Session",
    "physiotherapy": "Physiotherapy Session",
    "physio": "Physiotherapy Session",
    "physiotherapist": "Physiotherapy Session",
    "فزیوتھراپی": "Physiotherapy Session",
    # Dental Check-up (S010)
    "dental check-up": "Dental Check-up",
    "dental checkup": "Dental Check-up",
    "dental": "Dental Check-up",
    "dentist": "Dental Check-up",
    "daant": "Dental Check-up",
    "dant": "Dental Check-up",
    "دانت": "Dental Check-up",
    # Electricity Bill (S011)
    "electricity bill": "Electricity Bill",
    "bijli bill": "Electricity Bill",
    "bijli ka bill": "Electricity Bill",
    "ke bill": "Electricity Bill",
    "k-electric": "Electricity Bill",
    # Mobile Top-up (S012)
    "mobile top-up": "Mobile Top-up",
    "mobile topup": "Mobile Top-up",
    "top up": "Mobile Top-up",
    "topup": "Mobile Top-up",
    "balance": "Mobile Top-up",
    "easy load": "Mobile Top-up",
    "easyload": "Mobile Top-up",
    "load": "Mobile Top-up",
    "recharge": "Mobile Top-up",
    # Internet Bill (S013)
    "internet bill": "Internet Bill",
    "internet": "Internet Bill",
    "wifi bill": "Internet Bill",
    "wifi": "Internet Bill",
    "net bill": "Internet Bill",
    # Gas Bill (S014)
    "gas bill": "Gas Bill",
    "sui gas": "Gas Bill",
    "ssgc": "Gas Bill",
    "gas": "Gas Bill",
    # Home Tutor (Math) (S015)
    "home tutor (math)": "Home Tutor (Math)",
    "math tutor": "Home Tutor (Math)",
    "maths tutor": "Home Tutor (Math)",
    "math": "Home Tutor (Math)",
    "hisab": "Home Tutor (Math)",
    "tuition": "Home Tutor (Math)",
    "tutor": "Home Tutor (Math)",
    # Quran Tutor (S016)
    "quran tutor": "Quran Tutor",
    "quran": "Quran Tutor",
    "qari": "Quran Tutor",
    "hafiz": "Quran Tutor",
    "nazra": "Quran Tutor",
    "قرآن": "Quran Tutor",
    # Coding Class (S017)
    "coding class": "Coding Class",
    "coding": "Coding Class",
    "programming": "Coding Class",
    "python class": "Coding Class",
    "computer class": "Coding Class",
}

# Maps common spelling variations to exact area strings in providers.csv
AREA_ALIASES: Dict[str, str] = {
    "clifton": "Clifton",
    "کلفتن": "Clifton",
    "کلفٹن": "Clifton",
    "dha": "DHA",
    "defence": "DHA",
    "defense": "DHA",
    "ڈی ایچ اے": "DHA",
    "ڈیفنس": "DHA",
    "fb area": "FB Area",
    "f b area": "FB Area",
    "f.b. area": "FB Area",
    "federal b area": "FB Area",
    "gulistan e johar": "Gulistan-e-Johar",
    "gulistan-e-johar": "Gulistan-e-Johar",
    "gulistan e jauhar": "Gulistan-e-Johar",
    "gulistan-e-jauhar": "Gulistan-e-Johar",
    "johar": "Gulistan-e-Johar",
    "jauhar": "Gulistan-e-Johar",
    "gulshan e iqbal": "Gulshan-e-Iqbal",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "گلشن": "Gulshan-e-Iqbal",
    "korangi": "Korangi",
    "کورنگی": "Korangi",
    "lyari": "Lyari",
    "لیاری": "Lyari",
    "malir": "Malir",
    "ملیر": "Malir",
    "nazimabad": "Nazimabad",
    "ناظم آباد": "Nazimabad",
    "north nazimabad": "North Nazimabad",
    "n nazimabad": "North Nazimabad",
    "n. nazimabad": "North Nazimabad",
    "pechs": "PECHS",
    "p.e.c.h.s": "PECHS",
    "saddar": "Saddar",
    "sadar": "Saddar",
    "صدر": "Saddar",
}


def _clean_text(value: str) -> str:
    """Lowercase, trim, and normalize punctuation/spaces for matching."""
    text = str(value or "").strip().lower()
    text = re.sub(r"[_]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_service_name(raw_service: str, data_dir: Optional[Path] = None) -> Optional[str]:
    """Resolve an English, Roman Urdu, or Urdu service phrase to an actual service_name."""
    if not raw_service or not str(raw_service).strip():
        return None

    cleaned = _clean_text(raw_service)
    if cleaned in SERVICE_ALIASES:
        return SERVICE_ALIASES[cleaned]

    services_df = load_services(data_dir)
    actual_names = services_df["service_name"].tolist()

    # Exact case-insensitive match against services.csv
    for name in actual_names:
        if name.lower() == cleaned:
            return name

    # Check if any alias keyword appears inside a longer user phrase
    for alias in sorted(SERVICE_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", cleaned):
            return SERVICE_ALIASES[alias]

    # Partial substring match against actual service names
    for name in actual_names:
        if cleaned in name.lower() or name.lower() in cleaned:
            return name

    return None


def normalize_area_name(raw_area: str) -> Optional[str]:
    """Resolve common Karachi area spellings/aliases to canonical dataset names."""
    if not raw_area or not str(raw_area).strip():
        return None

    cleaned = _clean_text(raw_area)
    if cleaned in AREA_ALIASES:
        return AREA_ALIASES[cleaned]

    # Try replacing hyphens/dots with spaces for flexible matching
    dehyphenated = re.sub(r"[-.]", " ", cleaned)
    dehyphenated = re.sub(r"\s+", " ", dehyphenated).strip()
    if dehyphenated in AREA_ALIASES:
        return AREA_ALIASES[dehyphenated]

    # Match longer phrases containing a known area (check longest aliases first,
    # e.g., "north nazimabad" before "nazimabad")
    for alias in sorted(AREA_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", dehyphenated):
            return AREA_ALIASES[alias]

    return None


def normalize_date_input(raw_date: str, reference_date: Optional[datetime] = None) -> Optional[str]:
    """Normalize a date string (YYYY-MM-DD or today/tomorrow/kal/aaj/parson) to YYYY-MM-DD."""
    if not raw_date or not str(raw_date).strip():
        return None

    cleaned = _clean_text(raw_date)
    ref = reference_date or datetime.now()

    relative_offsets = {
        "today": 0,
        "aaj": 0,
        "aj": 0,
        "آج": 0,
        "tomorrow": 1,
        "tmrw": 1,
        "kal": 1,
        "کل": 1,
        "day after tomorrow": 2,
        "parson": 2,
        "parso": 2,
        "پرسوں": 2,
    }
    if cleaned in relative_offsets:
        target = ref + timedelta(days=relative_offsets[cleaned])
        return target.strftime("%Y-%m-%d")

    # Strict YYYY-MM-DD check
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y", "%b %d %Y"):
        try:
            parsed = datetime.strptime(str(raw_date).strip(), fmt)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return None


def normalize_time_slot(raw_time: str) -> Optional[str]:
    """Normalize user time expressions like '11 am', '3pm', '15:00' into HH:MM."""
    if not raw_time or not str(raw_time).strip():
        return None

    cleaned = _clean_text(raw_time)

    # Direct HH:MM 24-hour match
    match_24 = re.match(r"^(\d{1,2}):(\d{2})$", cleaned)
    if match_24:
        hour, minute = int(match_24.group(1)), int(match_24.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"

    # 12-hour format like "9 am", "3pm", "11:00 am"
    match_12 = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(am|pm)$", cleaned)
    if match_12:
        hour = int(match_12.group(1))
        minute = int(match_12.group(2) or "00")
        meridiem = match_12.group(3)
        if 1 <= hour <= 12 and 0 <= minute <= 59:
            if meridiem == "pm" and hour != 12:
                hour += 12
            elif meridiem == "am" and hour == 12:
                hour = 0
            return f"{hour:02d}:{minute:02d}"

    return None


def normalize_time_preferences(raw_time: str) -> List[str]:
    """Normalize exact times or time-of-day words (morning/afternoon/evening) to HH:MM list."""
    if not raw_time or not str(raw_time).strip():
        return []

    exact = normalize_time_slot(raw_time)
    if exact:
        return [exact]

    cleaned = _clean_text(raw_time)
    period_map = {
        "morning": ["09:00", "11:00"],
        "subah": ["09:00", "11:00"],
        "صبح": ["09:00", "11:00"],
        "afternoon": ["13:00", "15:00"],
        "dopahar": ["13:00", "15:00"],
        "دوپہر": ["13:00", "15:00"],
        "evening": ["17:00", "19:00"],
        "shaam": ["17:00", "19:00"],
        "sham": ["17:00", "19:00"],
        "night": ["19:00"],
        "raat": ["19:00"],
        "شام": ["17:00", "19:00"],
    }
    for keyword, slots in period_map.items():
        if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", cleaned):
            return slots

    return []


def _read_history_list(storage_path: Path) -> Dict[str, Any]:
    """Internal helper to read booking history JSON safely."""
    if not storage_path.exists():
        return {"ok": True, "bookings": [], "warning": None}
    try:
        content = storage_path.read_text(encoding="utf-8").strip()
        if not content:
            return {"ok": True, "bookings": [], "warning": None}
        data = json.loads(content)
        if not isinstance(data, list):
            return {
                "ok": False,
                "bookings": [],
                "error": "Booking history storage format is invalid (expected a JSON list).",
            }
        return {"ok": True, "bookings": data, "warning": None}
    except json.JSONDecodeError:
        return {
            "ok": False,
            "bookings": [],
            "error": "Booking history file is corrupted (invalid JSON). Could not load previous requests.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "bookings": [],
            "error": f"Could not read booking history: {exc}",
        }


def search_providers(
    service_name: str,
    area: str,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Search actual providers matching a service and Karachi area.

    Uses services.csv and providers.csv without fabricating any data.
    """
    if not service_name or not str(service_name).strip():
        return {
            "ok": False,
            "error": "Service name is required to search providers.",
            "providers": [],
            "count": 0,
        }
    if not area or not str(area).strip():
        return {
            "ok": False,
            "error": "Area/location is required to search providers.",
            "providers": [],
            "count": 0,
        }

    try:
        services_df = load_services(data_dir)
        providers_df = load_providers(data_dir)
    except DataLoadError as exc:
        return {"ok": False, "error": str(exc), "providers": [], "count": 0}

    canonical_service = normalize_service_name(service_name, data_dir=data_dir)
    if not canonical_service:
        available_services = services_df["service_name"].tolist()
        return {
            "ok": False,
            "error": f"No matching service found for '{service_name}'.",
            "available_services": available_services,
            "providers": [],
            "count": 0,
        }

    canonical_area = normalize_area_name(area)
    if not canonical_area:
        return {
            "ok": False,
            "error": f"Area '{area}' was not recognized in our Karachi service areas.",
            "providers": [],
            "count": 0,
        }

    service_row = services_df[services_df["service_name"] == canonical_service].iloc[0]
    service_id = service_row["service_id"]

    # Filter providers by service_id first
    service_providers = providers_df[providers_df["service_id"] == service_id].copy()

    # Check semicolon-separated areas_served case-insensitively
    matched_rows = []
    for _, row in service_providers.iterrows():
        served_list = [a.strip() for a in str(row["areas_served"]).split(";") if a.strip()]
        if any(a.lower() == canonical_area.lower() for a in served_list):
            matched_rows.append(
                {
                    "provider_id": row["provider_id"],
                    "provider_name": row["provider_name"],
                    "service_id": row["service_id"],
                    "service_name": service_row["service_name"],
                    "category": service_row["category"],
                    "areas_served": served_list,
                    "rating_avg": float(row["rating_avg"]),
                    "years_experience": int(row["years_experience"]),
                    "verified": bool(row["verified"]),
                    "joined_date": str(row["joined_date"]),
                    "min_price_pkr": int(service_row["min_price_pkr"]),
                    "max_price_pkr": int(service_row["max_price_pkr"]),
                }
            )

    if not matched_rows:
        return {
            "ok": True,
            "service": {
                "service_id": service_id,
                "service_name": service_row["service_name"],
                "category": service_row["category"],
                "min_price_pkr": int(service_row["min_price_pkr"]),
                "max_price_pkr": int(service_row["max_price_pkr"]),
            },
            "area": canonical_area,
            "providers": [],
            "count": 0,
            "message": f"No {canonical_service} providers found serving {canonical_area}.",
        }

    # Sort deterministically by verified, rating_avg, years_experience
    matched_rows.sort(
        key=lambda p: (p["verified"], p["rating_avg"], p["years_experience"]),
        reverse=True,
    )

    return {
        "ok": True,
        "service": {
            "service_id": service_id,
            "service_name": service_row["service_name"],
            "category": service_row["category"],
            "min_price_pkr": int(service_row["min_price_pkr"]),
            "max_price_pkr": int(service_row["max_price_pkr"]),
        },
        "area": canonical_area,
        "providers": matched_rows,
        "count": len(matched_rows),
        "message": f"Found {len(matched_rows)} {canonical_service} provider(s) serving {canonical_area}.",
    }


def check_availability(
    provider_id: str,
    date: str,
    data_dir: Optional[Path] = None,
    storage_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Check actual available time slots for a provider on a specific date."""
    if not provider_id or not str(provider_id).strip():
        return {"ok": False, "error": "Provider ID is required.", "available_slots": []}

    normalized_date = normalize_date_input(date)
    if not normalized_date:
        return {
            "ok": False,
            "error": f"Invalid date '{date}'. Please provide a valid date in YYYY-MM-DD format (e.g., 2026-12-07).",
            "available_slots": [],
        }

    try:
        providers_df = load_providers(data_dir)
        availability_df = load_availability(data_dir)
    except DataLoadError as exc:
        return {"ok": False, "error": str(exc), "available_slots": []}

    pid = str(provider_id).strip().upper()
    if pid not in providers_df["provider_id"].values:
        return {
            "ok": False,
            "error": f"Provider ID '{provider_id}' does not exist in providers dataset.",
            "available_slots": [],
        }

    matching = availability_df[
        (availability_df["provider_id"] == pid) & (availability_df["date"] == normalized_date)
    ]
    dataset_slots = sorted(matching["slot"].unique().tolist())

    # Exclude slots already saved in booking_history.json for the same provider and date
    hist_path = Path(storage_path) if storage_path else DEFAULT_STORAGE_PATH
    hist_result = _read_history_list(hist_path)
    booked_slots = set()
    if hist_result.get("ok"):
        for booking in hist_result["bookings"]:
            if (
                str(booking.get("provider_id", "")).upper() == pid
                and str(booking.get("date", "")) == normalized_date
            ):
                booked_slots.add(str(booking.get("slot", "")))

    available_slots = [slot for slot in dataset_slots if slot not in booked_slots]

    if not available_slots:
        valid_dates = get_available_dates(data_dir)
        date_hint = (
            f" Available dataset dates are {valid_dates[0]} to {valid_dates[-1]}."
            if valid_dates
            else ""
        )
        return {
            "ok": True,
            "provider_id": pid,
            "date": normalized_date,
            "available_slots": [],
            "message": f"No available slots found for provider {pid} on {normalized_date}.{date_hint}",
        }

    return {
        "ok": True,
        "provider_id": pid,
        "date": normalized_date,
        "available_slots": available_slots,
        "message": f"Provider {pid} has {len(available_slots)} available slot(s) on {normalized_date}.",
    }


def recommend_providers(
    service_name: str,
    area: str,
    date: str,
    preferred_time: str = "",
    data_dir: Optional[Path] = None,
    storage_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Search providers and check availability to recommend the best real matches."""
    normalized_date = normalize_date_input(date)
    if not normalized_date:
        valid_dates = []
        try:
            valid_dates = get_available_dates(data_dir)
        except DataLoadError:
            pass
        hint = (
            f" Dataset covers {valid_dates[0]} to {valid_dates[-1]}."
            if valid_dates
            else ""
        )
        return {
            "ok": False,
            "error": f"Invalid date '{date}'. Please use YYYY-MM-DD format.{hint}",
            "recommendations": [],
        }

    search_res = search_providers(service_name, area, data_dir=data_dir)
    if not search_res.get("ok"):
        return {
            "ok": False,
            "error": search_res.get("error", "Provider search failed."),
            "recommendations": [],
        }

    providers = search_res.get("providers", [])
    if not providers:
        return {
            "ok": True,
            "service": search_res.get("service"),
            "area": search_res.get("area"),
            "date": normalized_date,
            "recommendations": [],
            "message": search_res.get("message", "No providers found."),
        }

    preferred_slots = normalize_time_preferences(preferred_time) if preferred_time else []
    normalized_pref_slot = preferred_slots[0] if len(preferred_slots) == 1 else None

    available_recs: List[Dict[str, Any]] = []
    unavailable_count = 0

    for provider in providers:
        avail_res = check_availability(
            provider["provider_id"],
            normalized_date,
            data_dir=data_dir,
            storage_path=storage_path,
        )
        slots = avail_res.get("available_slots", []) if avail_res.get("ok") else []
        if not slots:
            unavailable_count += 1
            continue

        matched_pref = [s for s in slots if s in preferred_slots]
        matches_pref_time = bool(matched_pref)
        verified_label = "Verified" if provider["verified"] else "Unverified"
        reason_parts = [
            verified_label,
            f"Rating {provider['rating_avg']:.2f}/5.0",
            f"{provider['years_experience']} yrs experience",
            f"Serves {search_res['area']}",
        ]
        if matches_pref_time:
            reason_parts.insert(0, f"Matches preferred time ({', '.join(matched_pref)})")

        rec = {
            **provider,
            "requested_area": search_res["area"],
            "date": normalized_date,
            "available_slots": slots,
            "matches_preferred_time": matches_pref_time,
            "recommendation_reason": " | ".join(reason_parts),
        }
        available_recs.append(rec)

    available_recs.sort(
        key=lambda r: (
            r["matches_preferred_time"],
            r["verified"],
            r["rating_avg"],
            r["years_experience"],
        ),
        reverse=True,
    )

    if not available_recs:
        valid_dates = get_available_dates(data_dir)
        date_hint = (
            f" Available dates in dataset: {valid_dates[0]} to {valid_dates[-1]}."
            if valid_dates
            else ""
        )
        return {
            "ok": True,
            "service": search_res["service"],
            "area": search_res["area"],
            "date": normalized_date,
            "recommendations": [],
            "message": (
                f"Found {len(providers)} {search_res['service']['service_name']} provider(s) in "
                f"{search_res['area']}, but none have open slots on {normalized_date}.{date_hint}"
            ),
        }

    return {
        "ok": True,
        "service": search_res["service"],
        "area": search_res["area"],
        "date": normalized_date,
        "preferred_slot": normalized_pref_slot,
        "recommendations": available_recs,
        "unavailable_providers_count": unavailable_count,
        "message": (
            f"Found {len(available_recs)} available {search_res['service']['service_name']} "
            f"provider(s) in {search_res['area']} on {normalized_date}."
        ),
    }


def save_booking_request(
    provider_id: str,
    service_id: str,
    date: str,
    slot: str,
    area: str = "",
    user_approved: bool = False,
    customer_note: str = "",
    data_dir: Optional[Path] = None,
    storage_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and save a demo booking request to JSON ONLY after explicit user approval."""
    if not user_approved:
        return {
            "ok": False,
            "error": "Explicit user approval is required before saving a booking request.",
        }

    normalized_date = normalize_date_input(date)
    if not normalized_date:
        return {"ok": False, "error": f"Invalid booking date '{date}'."}

    normalized_slot = normalize_time_slot(slot)
    if not normalized_slot:
        return {"ok": False, "error": f"Invalid booking time slot '{slot}'."}

    try:
        providers_df = load_providers(data_dir)
        services_df = load_services(data_dir)
    except DataLoadError as exc:
        return {"ok": False, "error": str(exc)}

    pid = str(provider_id).strip().upper()
    sid = str(service_id).strip().upper()

    provider_match = providers_df[providers_df["provider_id"] == pid]
    if provider_match.empty:
        return {"ok": False, "error": f"Invalid provider ID '{provider_id}'."}

    service_match = services_df[services_df["service_id"] == sid]
    if service_match.empty:
        return {"ok": False, "error": f"Invalid service ID '{service_id}'."}

    provider_row = provider_match.iloc[0]
    service_row = service_match.iloc[0]

    if provider_row["service_id"] != sid:
        return {
            "ok": False,
            "error": (
                f"Provider {provider_row['provider_name']} ({pid}) provides "
                f"{provider_row['service_id']}, not {sid}."
            ),
        }

    served_areas = [a.strip() for a in str(provider_row["areas_served"]).split(";") if a.strip()]
    resolved_area = normalize_area_name(area) if area else ""
    if area and resolved_area and not any(a.lower() == resolved_area.lower() for a in served_areas):
        return {
            "ok": False,
            "error": f"Provider {provider_row['provider_name']} does not serve {resolved_area}.",
        }

    # Verify slot is still available (both in CSV and not already booked in JSON)
    avail_res = check_availability(
        pid,
        normalized_date,
        data_dir=data_dir,
        storage_path=storage_path,
    )
    if not avail_res.get("ok"):
        return {"ok": False, "error": avail_res.get("error", "Could not verify availability.")}

    if normalized_slot not in avail_res.get("available_slots", []):
        return {
            "ok": False,
            "error": (
                f"Time slot {normalized_slot} on {normalized_date} is not available "
                f"for {provider_row['provider_name']} (it may be unscheduled or already requested)."
            ),
        }

    hist_path = Path(storage_path) if storage_path else DEFAULT_STORAGE_PATH
    hist_result = _read_history_list(hist_path)
    if not hist_result.get("ok"):
        return {"ok": False, "error": hist_result.get("error", "Cannot access booking history.")}

    bookings = hist_result["bookings"]

    # Double-check duplicate request guard
    for existing in bookings:
        if (
            str(existing.get("provider_id", "")).upper() == pid
            and str(existing.get("date", "")) == normalized_date
            and str(existing.get("slot", "")) == normalized_slot
        ):
            return {
                "ok": False,
                "error": f"Duplicate booking request detected for {pid} on {normalized_date} at {normalized_slot}.",
            }

    request_id = f"SAH-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    new_record = {
        "request_id": request_id,
        "provider_id": pid,
        "provider_name": str(provider_row["provider_name"]),
        "service_id": sid,
        "service_name": str(service_row["service_name"]),
        "category": str(service_row["category"]),
        "area": resolved_area or ", ".join(served_areas),
        "date": normalized_date,
        "slot": normalized_slot,
        "price_range_pkr": f"{int(service_row['min_price_pkr'])} - {int(service_row['max_price_pkr'])} PKR",
        "status": "Demo Request Saved",
        "is_demo": True,
        "customer_note": str(customer_note or "").strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    bookings.append(new_record)

    try:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(json.dumps(bookings, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"Failed to save booking request: {exc}"}

    return {
        "ok": True,
        "booking": new_record,
        "message": (
            f"Demo booking request {request_id} saved for {new_record['provider_name']} "
            f"({new_record['service_name']}) on {normalized_date} at {normalized_slot}."
        ),
    }


def get_booking_history(storage_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read saved demo booking requests from JSON, handling missing or corrupted files."""
    hist_path = Path(storage_path) if storage_path else DEFAULT_STORAGE_PATH
    result = _read_history_list(hist_path)
    if not result.get("ok"):
        return {
            "ok": False,
            "bookings": [],
            "error": result.get("error", "Could not read booking history."),
        }

    # Return newest bookings first for clear display
    bookings = list(reversed(result["bookings"]))
    return {
        "ok": True,
        "bookings": bookings,
        "count": len(bookings),
    }

