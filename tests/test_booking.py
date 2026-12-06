"""Pytest suite for Sahulat AI booking tools, data loader, AI agent, and voice."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from groq import APIConnectionError, RateLimitError
import httpx
import pytest

from utils.ai_agent import detect_user_language, run_booking_agent
from utils.booking_tools import (
    check_availability,
    get_booking_history,
    normalize_area_name,
    normalize_date_input,
    normalize_service_name,
    normalize_time_preferences,
    recommend_providers,
    save_booking_request,
    search_providers,
)
from utils.data_loader import (
    DataLoadError,
    load_bookings_lookup,
    load_core_datasets,
)
from utils.voice_assistant import build_speech_synthesis_html, transcribe_audio


# ---------------------------------------------------------------------------
# Dataset & Normalization Tests
# ---------------------------------------------------------------------------

def test_core_datasets_and_optional_excel_load():
    datasets = load_core_datasets()
    assert not datasets["services"].empty
    assert not datasets["providers"].empty
    assert not datasets["availability"].empty

    lookup_df = load_bookings_lookup()
    assert lookup_df is not None
    assert "booking_id" in lookup_df.columns


def test_missing_csv_raises_data_load_error(tmp_path):
    with pytest.raises(DataLoadError):
        load_core_datasets(data_dir=tmp_path)


def test_roman_urdu_and_area_normalization():
    assert normalize_service_name("bijli wala") == "Electrician"
    assert normalize_service_name("plamber") == "Plumber"
    assert normalize_service_name("ac theek karwana hai") == "AC Repair"
    assert normalize_area_name("Defence") == "DHA"
    assert normalize_area_name("jauhar") == "Gulistan-e-Johar"
    assert normalize_area_name("gulshan") == "Gulshan-e-Iqbal"
    assert normalize_area_name("n. nazimabad") == "North Nazimabad"
    assert detect_user_language("Mujhe kal DHA mein electrician chahiye") == "Roman Urdu"
    assert detect_user_language("مجھے پلمبر چاہیے") == "Urdu"


# ---------------------------------------------------------------------------
# TEST 1: VALID BOOKING (Approval Required + Persistence + Duplicate Guard)
# ---------------------------------------------------------------------------

def test_valid_booking_workflow(tmp_path):
    storage_file = tmp_path / "booking_history.json"

    rec_res = recommend_providers(
        service_name="Electrician",
        area="DHA",
        date="2026-12-07",
        storage_path=storage_file,
    )
    assert rec_res["ok"] is True
    assert len(rec_res["recommendations"]) > 0

    chosen = rec_res["recommendations"][0]
    chosen_slot = chosen["available_slots"][0]

    # Must NOT save without explicit user approval
    unapproved = save_booking_request(
        provider_id=chosen["provider_id"],
        service_id=chosen["service_id"],
        date="2026-12-07",
        slot=chosen_slot,
        area="DHA",
        user_approved=False,
        storage_path=storage_file,
    )
    assert unapproved["ok"] is False
    assert "approval" in unapproved["error"].lower()
    assert get_booking_history(storage_path=storage_file)["bookings"] == []

    # Save after explicit user approval
    approved = save_booking_request(
        provider_id=chosen["provider_id"],
        service_id=chosen["service_id"],
        date="2026-12-07",
        slot=chosen_slot,
        area="DHA",
        user_approved=True,
        storage_path=storage_file,
    )
    assert approved["ok"] is True
    assert approved["booking"]["request_id"].startswith("SAH-")
    assert approved["booking"]["is_demo"] is True

    # History persists
    hist = get_booking_history(storage_path=storage_file)
    assert hist["ok"] is True
    assert len(hist["bookings"]) == 1
    assert hist["bookings"][0]["provider_id"] == chosen["provider_id"]

    # Duplicate booking for same provider, date, and slot is blocked
    duplicate = save_booking_request(
        provider_id=chosen["provider_id"],
        service_id=chosen["service_id"],
        date="2026-12-07",
        slot=chosen_slot,
        area="DHA",
        user_approved=True,
        storage_path=storage_file,
    )
    assert duplicate["ok"] is False


# ---------------------------------------------------------------------------
# TEST 2: NO MATCHING PROVIDER
# ---------------------------------------------------------------------------

def test_no_matching_provider(tmp_path):
    storage_file = tmp_path / "booking_history.json"

    unknown_service = search_providers("Helicopter Pilot", "DHA")
    assert unknown_service["ok"] is False
    assert unknown_service["providers"] == []

    unknown_area = search_providers("Electrician", "Mars Colony")
    assert unknown_area["ok"] is False
    assert unknown_area["providers"] == []

    # Valid service + valid area with no available slots on out-of-window date
    no_slots_date = recommend_providers(
        service_name="Electrician",
        area="DHA",
        date="2026-12-25",
        storage_path=storage_file,
    )
    assert no_slots_date["ok"] is True
    assert no_slots_date["recommendations"] == []
    assert "no" in no_slots_date["message"].lower()
    assert get_booking_history(storage_path=storage_file)["bookings"] == []


# ---------------------------------------------------------------------------
# TEST 3: INCOMPLETE REQUEST (Mocked LLM asks clarification, no tool calls)
# ---------------------------------------------------------------------------

def test_incomplete_request_asks_clarification(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    storage_file = tmp_path / "booking_history.json"

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Which Karachi area and date do you need the electrician for?",
                    tool_calls=None,
                )
            )
        ]
    )

    result = run_booking_agent(
        user_message="I need an electrician",
        client=mock_client,
        storage_path=storage_file,
    )
    assert result["ok"] is True
    assert result["tool_calls_made"] == []
    assert result["recommendations"] == []
    assert "area" in result["reply"].lower()
    assert get_booking_history(storage_path=storage_file)["bookings"] == []


# ---------------------------------------------------------------------------
# Mocked Groq Tool Calling End-to-End Test
# ---------------------------------------------------------------------------

def test_mocked_agent_executes_real_python_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    storage_file = tmp_path / "booking_history.json"

    tool_call_obj = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(
            name="recommend_providers",
            arguments=json.dumps(
                {
                    "service_name": "bijli wala",
                    "area": "DHA",
                    "date": "2026-12-07",
                }
            ),
        ),
    )
    first_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="", tool_calls=[tool_call_obj])
            )
        ]
    )
    second_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Amna Farooqui (P0037) is available in DHA on 2026-12-07 at 09:00 and 17:00.",
                    tool_calls=None,
                )
            )
        ]
    )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [first_response, second_response]

    result = run_booking_agent(
        user_message="Mujhe kal DHA mein bijli wala chahiye",
        client=mock_client,
        storage_path=storage_file,
    )

    assert result["ok"] is True
    assert result["language"] == "Roman Urdu"
    assert len(result["tool_calls_made"]) == 1
    assert result["tool_calls_made"][0]["tool"] == "recommend_providers"
    assert len(result["recommendations"]) > 0
    assert result["recommendations"][0]["provider_id"] == "P0037"
    # Still never auto-saved without user confirmation
    assert get_booking_history(storage_path=storage_file)["bookings"] == []


# ---------------------------------------------------------------------------
# Invalid Date, Unavailable Slot, Corrupted History, API Errors, & Voice
# ---------------------------------------------------------------------------

def test_invalid_date_and_unavailable_slot(tmp_path):
    storage_file = tmp_path / "booking_history.json"

    assert normalize_date_input("not-a-date") is None

    bad_avail = check_availability("P0037", "invalid-date", storage_path=storage_file)
    assert bad_avail["ok"] is False

    # P0037 is Electrician (S002), test saving an unavailable slot like 23:00
    bad_slot = save_booking_request(
        provider_id="P0037",
        service_id="S002",
        date="2026-12-07",
        slot="23:00",
        area="DHA",
        user_approved=True,
        storage_path=storage_file,
    )
    assert bad_slot["ok"] is False
    assert "not available" in bad_slot["error"].lower()


def test_corrupted_booking_history_json(tmp_path):
    corrupt_file = tmp_path / "booking_history.json"
    corrupt_file.write_text("{corrupt json", encoding="utf-8")

    hist = get_booking_history(storage_path=corrupt_file)
    assert hist["ok"] is False
    assert hist["bookings"] == []
    assert "corrupted" in hist["error"].lower()


def test_missing_api_key_handled_gracefully(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("utils.ai_agent.load_dotenv", lambda: None)
    monkeypatch.setattr("utils.voice_assistant.load_dotenv", lambda: None)

    agent_res = run_booking_agent("Need an electrician in DHA tomorrow", storage_path=tmp_path / "b.json")
    assert agent_res["ok"] is False
    assert "api key" in agent_res["reply"].lower()

    voice_res = transcribe_audio(b"0" * 500)
    assert voice_res["ok"] is False
    assert "api key" in voice_res["error"].lower()


def test_api_failure_handled_gracefully(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    mock_client.chat.completions.create.side_effect = RateLimitError(
        message="Rate limit exceeded",
        response=resp,
        body=None,
    )

    res = run_booking_agent("Need a plumber in Clifton today", client=mock_client)
    assert res["ok"] is False
    assert "rate limit" in res["reply"].lower()

    conn_client = MagicMock()
    conn_client.chat.completions.create.side_effect = APIConnectionError(request=req)
    res2 = run_booking_agent("Need a plumber in Clifton today", client=conn_client)
    assert res2["ok"] is False
    assert "connect" in res2["reply"].lower()


def test_voice_transcription_and_tts_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    empty_res = transcribe_audio(b"")
    assert empty_res["ok"] is False

    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.return_value = SimpleNamespace(
        text="Mujhe kal DHA mein electrician chahiye"
    )
    ok_res = transcribe_audio(
        audio_bytes=b"RIFF" + b"\x00" * 300,
        file_name="sample.wav",
        language_hint="Auto-detect",
        client=mock_client,
    )
    assert ok_res["ok"] is True
    assert "electrician" in ok_res["text"].lower()

    tts_html = build_speech_synthesis_html("Booking confirmed", language="Urdu")
    assert "speechSynthesis" in tts_html
    assert "Urdu voice is not installed" in tts_html


def test_time_of_day_preference_ranking(tmp_path):
    assert normalize_time_preferences("afternoon") == ["13:00", "15:00"]
    assert normalize_time_preferences("shaam") == ["17:00", "19:00"]
    assert normalize_time_preferences("subah") == ["09:00", "11:00"]

    rec = recommend_providers(
        service_name="Plumber",
        area="Clifton",
        date="2026-12-07",
        preferred_time="afternoon",
        storage_path=tmp_path / "b.json",
    )
    assert rec["ok"] is True
    assert len(rec["recommendations"]) > 0
    top = rec["recommendations"][0]
    assert top["matches_preferred_time"] is True
    assert any(s in ("13:00", "15:00") for s in top["available_slots"])


def test_sequential_search_and_availability_tool_assembly(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    storage_file = tmp_path / "booking_history.json"

    tc_search = SimpleNamespace(
        id="call_s",
        function=SimpleNamespace(
            name="search_providers",
            arguments=json.dumps({"service_name": "Electrician", "area": "DHA"}),
        ),
    )
    tc_avail = SimpleNamespace(
        id="call_a",
        function=SimpleNamespace(
            name="check_availability",
            arguments=json.dumps({"provider_id": "P0037", "date": "2026-12-07"}),
        ),
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc_search]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc_avail]))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Amna Farooqui is available.", tool_calls=None))]),
    ]

    res = run_booking_agent(
        user_message="Need an electrician in DHA on 2026-12-07",
        client=mock_client,
        storage_path=storage_file,
    )
    assert res["ok"] is True
    assert len(res["recommendations"]) == 1
    assert res["recommendations"][0]["provider_id"] == "P0037"


def test_streamlit_ui_booking_flow(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    storage_file = tmp_path / "booking_history.json"
    monkeypatch.setattr("utils.booking_tools.DEFAULT_STORAGE_PATH", storage_file)

    fake_rec = recommend_providers(
        service_name="Electrician",
        area="DHA",
        date="2026-12-07",
        storage_path=storage_file,
    )
    chosen = fake_rec["recommendations"][0]
    chosen_slot = chosen["available_slots"][0]

    def fake_agent(user_message, conversation_history=None, preferred_language="Auto-detect"):
        return {
            "ok": True,
            "reply": f"Found {chosen['provider_name']} available in DHA on 2026-12-07.",
            "error": None,
            "language": "English",
            "recommendations": fake_rec["recommendations"],
            "search_context": {
                "service_id": chosen["service_id"],
                "service_name": chosen["service_name"],
                "area": "DHA",
                "date": "2026-12-07",
            },
            "tool_calls_made": [{"tool": "recommend_providers", "ok": True}],
            "updated_messages": [{"role": "user", "content": user_message}],
        }

    monkeypatch.setattr("utils.ai_agent.run_booking_agent", fake_agent)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Send chat request via chat_input
    at.chat_input(key="main_chat_input").set_value("I need an electrician in DHA tomorrow").run()
    assert not at.exception
    assert len(at.session_state["recommendations"]) > 0

    # Click the first slot button on the provider card
    slot_key = f"slot_{chosen['provider_id']}_{chosen_slot}"
    at.button(key=slot_key).click().run()
    assert not at.exception
    assert at.session_state["selected_provider_id"] == chosen["provider_id"]
    assert at.session_state["selected_slot"] == chosen_slot

    # Booking is NOT saved before confirmation
    assert get_booking_history(storage_path=storage_file)["bookings"] == []

    # Click explicit Confirm Booking Request button
    confirm_btns = [b for b in at.button if b.label == "Confirm Booking Request"]
    assert len(confirm_btns) == 1
    confirm_btns[0].click().run()
    assert not at.exception

    # Booking IS saved after confirmation
    saved = get_booking_history(storage_path=storage_file)["bookings"]
    assert len(saved) == 1
    assert saved[0]["provider_id"] == chosen["provider_id"]
    assert saved[0]["slot"] == chosen_slot
