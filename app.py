"""SAHULAT AI – Smart Voice-Enabled AI Booking Assistant.

Clean, customer-facing Streamlit application for booking everyday services
in Karachi using natural text or voice (English, Roman Urdu, and Urdu).
"""

import hashlib
from typing import Any, Dict, List
import streamlit as st

from utils.ai_agent import run_booking_agent
from utils.booking_tools import (
    check_availability,
    get_booking_history,
    save_booking_request,
)
from utils.data_loader import (
    DataLoadError,
    get_all_areas,
    get_all_services,
    get_available_dates,
)
from utils.voice_assistant import build_speech_synthesis_html, transcribe_audio


st.set_page_config(
    page_title="Sahulat AI – Service Booking Assistant",
    page_icon="🌿",
    layout="wide",
)

# Priority everyday shortcuts (filtered at runtime against actual services.csv)
SHORTCUT_CANDIDATES = [
    ("⚡ Electrician", "Electrician"),
    ("🔧 Plumber", "Plumber"),
    ("❄️ AC Repair", "AC Repair"),
    ("🧹 Deep Cleaning", "Deep Cleaning"),
    ("🪚 Carpenter", "Carpenter"),
    ("🩺 GP Consultation", "GP Consultation"),
]


def _inject_styles() -> None:
    """Apply minimal, modern white-and-deep-green consumer product styling."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1080px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .brand-logo {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            background: #145A32;
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .brand-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #112118;
            line-height: 1.15;
            margin: 0;
        }
        .brand-subtitle {
            font-size: 0.92rem;
            color: #4A6355;
            margin: 0.15rem 0 0 0;
        }
        .voice-pill {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .pill-ready { background: #EEF6F1; color: #145A32; border: 1px solid #C8E2D2; }
        .pill-done { background: #E4F5EA; color: #145A32; border: 1px solid #9FD5B3; }
        .pill-error { background: #FDECEC; color: #9B1C1C; border: 1px solid #F5BDBD; }
        .verified-tag {
            display: inline-block;
            background: #E6F4EC;
            color: #145A32;
            border: 1px solid #B7DEC6;
            border-radius: 999px;
            padding: 1px 8px;
            font-size: 0.74rem;
            font-weight: 600;
            margin-left: 6px;
        }
        .unverified-tag {
            display: inline-block;
            background: #F3F4F4;
            color: #5C6760;
            border: 1px solid #D8DDDD;
            border-radius: 999px;
            padding: 1px 8px;
            font-size: 0.74rem;
            font-weight: 600;
            margin-left: 6px;
        }
        .summary-card {
            background: #F7FBF8;
            border: 1px solid #CBE3D4;
            border-left: 4px solid #145A32;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin: 0.5rem 0 0.85rem 0;
            line-height: 1.65;
            color: #14241B;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    """Initialize Streamlit session state keys safely."""
    defaults: Dict[str, Any] = {
        "agent_messages": [],
        "chat_display": [
            {
                "role": "assistant",
                "content": "Welcome to Sahulat AI! What service do you need today?",
            }
        ],
        "preferred_language": "Auto-detect",
        "detected_language": "English",
        "recommendations": [],
        "search_context": {},
        "selected_provider_id": None,
        "selected_slot": None,
        "voice_state": "ready",  # ready | completed | failed
        "voice_transcript": "",
        "voice_error": "",
        "last_audio_hash": "",
        "voice_widget_key": 0,
        "last_booking_confirmation": None,
        "last_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_conversation() -> None:
    """Start a clean conversation while preserving saved booking history."""
    st.session_state["agent_messages"] = []
    st.session_state["chat_display"] = [
        {
            "role": "assistant",
            "content": "Welcome to Sahulat AI! What service do you need today?",
        }
    ]
    st.session_state["recommendations"] = []
    st.session_state["search_context"] = {}
    st.session_state["selected_provider_id"] = None
    st.session_state["selected_slot"] = None
    st.session_state["voice_state"] = "ready"
    st.session_state["voice_transcript"] = ""
    st.session_state["voice_error"] = ""
    st.session_state["last_audio_hash"] = ""
    st.session_state["voice_widget_key"] += 1
    st.session_state["last_booking_confirmation"] = None
    st.session_state["last_error"] = None


def _send_to_assistant(text: str) -> None:
    """Send a customer message (typed, shortcut, or voice transcript) to the Groq agent."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return

    st.session_state["last_error"] = None
    st.session_state["last_booking_confirmation"] = None
    st.session_state["chat_display"].append({"role": "user", "content": cleaned})

    with st.spinner("Finding matching providers and checking availability..."):
        result = run_booking_agent(
            user_message=cleaned,
            conversation_history=st.session_state["agent_messages"],
            preferred_language=st.session_state["preferred_language"],
        )

    st.session_state["detected_language"] = result.get("language", "English")
    st.session_state["chat_display"].append(
        {"role": "assistant", "content": result.get("reply", "")}
    )

    if result.get("ok"):
        st.session_state["agent_messages"] = result.get("updated_messages", [])
        if result.get("tool_calls_made"):
            recs = result.get("recommendations", [])
            st.session_state["recommendations"] = recs
            st.session_state["search_context"] = result.get("search_context", {})
            st.session_state["selected_provider_id"] = None
            st.session_state["selected_slot"] = None
    else:
        st.session_state["last_error"] = result.get("error")


def _render_header() -> None:
    """Render minimal top header with branding, language selector, and New Chat."""
    h_left, h_lang, h_btn = st.columns([3.2, 1.3, 0.9], vertical_alignment="center")
    with h_left:
        st.markdown(
            """
            <div class="brand-wrap">
                <div class="brand-logo">S</div>
                <div>
                    <p class="brand-title">Sahulat AI</p>
                    <p class="brand-subtitle">Your AI-powered service booking assistant.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_lang:
        lang_options = ["Auto-detect", "English", "Roman Urdu", "Urdu"]
        idx = lang_options.index(st.session_state["preferred_language"])
        st.session_state["preferred_language"] = st.selectbox(
            "Language",
            options=lang_options,
            index=idx,
            label_visibility="collapsed",
        )
    with h_btn:
        if st.button("New Chat", use_container_width=True):
            _reset_conversation()
            st.rerun()
    st.divider()


def _render_service_shortcuts(available_services: List[str]) -> None:
    """Show compact service shortcuts grounded in services.csv."""
    valid_shortcuts = [
        (label, name)
        for label, name in SHORTCUT_CANDIDATES
        if name in available_services
    ]
    if not valid_shortcuts:
        return

    cols = st.columns(len(valid_shortcuts))
    for col, (label, service_name) in zip(cols, valid_shortcuts):
        if col.button(label, key=f"shortcut_{service_name}", use_container_width=True):
            _send_to_assistant(f"I need a {service_name}.")
            st.rerun()


def _render_voice_recorder() -> None:
    """Render a single, clean microphone recorder with clear state feedback."""
    state = st.session_state["voice_state"]

    with st.container(border=True):
        top_left, top_right = st.columns([2.2, 1.8], vertical_alignment="center")
        with top_left:
            st.markdown("**🎙️ Voice Booking** — Speak in Urdu or English")
        with top_right:
            if state == "completed":
                st.markdown(
                    '<span class="voice-pill pill-done">● Transcription completed</span>',
                    unsafe_allow_html=True,
                )
            elif state == "failed":
                st.markdown(
                    '<span class="voice-pill pill-error">● Transcription failed</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="voice-pill pill-ready">● Ready to record</span>',
                    unsafe_allow_html=True,
                )

        audio_val = st.audio_input(
            "Click the microphone to record, then click stop when finished",
            key=f"voice_recorder_{st.session_state['voice_widget_key']}",
        )

        # Automatically transcribe as soon as a new recording stops
        if audio_val is not None:
            audio_bytes = audio_val.getvalue()
            audio_hash = hashlib.sha256(audio_bytes).hexdigest()
            if audio_hash != st.session_state["last_audio_hash"]:
                st.session_state["last_audio_hash"] = audio_hash
                lang_pref = st.session_state.get("preferred_language", "Auto-detect")
                whisper_hint = lang_pref if lang_pref in ("English", "Urdu") else "Auto-detect"

                with st.spinner("Processing audio..."):
                    t_res = transcribe_audio(
                        audio_bytes=audio_bytes,
                        file_name=getattr(audio_val, "name", "recording.wav"),
                        language_hint=whisper_hint,
                    )

                if t_res.get("ok"):
                    st.session_state["voice_state"] = "completed"
                    st.session_state["voice_transcript"] = t_res["text"]
                    st.session_state["voice_error"] = ""
                else:
                    st.session_state["voice_state"] = "failed"
                    st.session_state["voice_transcript"] = ""
                    st.session_state["voice_error"] = t_res.get(
                        "error", "Could not transcribe audio. Please try again or type below."
                    )
                st.rerun()

        if st.session_state["voice_state"] == "failed" and st.session_state["voice_error"]:
            st.error(st.session_state["voice_error"])
            if st.button("Reset microphone", key="reset_mic_err"):
                st.session_state["voice_state"] = "ready"
                st.session_state["voice_error"] = ""
                st.session_state["last_audio_hash"] = ""
                st.session_state["voice_widget_key"] += 1
                st.rerun()

        if st.session_state["voice_state"] == "completed":
            edited = st.text_area(
                "Review or edit your transcribed request",
                value=st.session_state["voice_transcript"],
                height=72,
                key="voice_edit_box",
            )
            st.session_state["voice_transcript"] = edited
            b1, b2, _ = st.columns([1.4, 1.0, 2.6])
            if b1.button("Send to assistant", type="primary", use_container_width=True):
                if edited.strip():
                    msg = edited.strip()
                    st.session_state["voice_state"] = "ready"
                    st.session_state["voice_transcript"] = ""
                    st.session_state["last_audio_hash"] = ""
                    st.session_state["voice_widget_key"] += 1
                    _send_to_assistant(msg)
                    st.rerun()
                else:
                    st.warning("Please enter text or record again before sending.")
            if b2.button("Clear", use_container_width=True):
                st.session_state["voice_state"] = "ready"
                st.session_state["voice_transcript"] = ""
                st.session_state["last_audio_hash"] = ""
                st.session_state["voice_widget_key"] += 1
                st.rerun()


def _render_chat_area() -> None:
    """Render the central chat conversation, TTS playback, and text input."""
    chat_container = st.container(height=360, border=True)
    with chat_container:
        for msg in st.session_state["chat_display"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    if st.session_state.get("last_error"):
        st.warning(st.session_state["last_error"])

    # Speak latest assistant response (non-blocking browser speech synthesis)
    assistant_msgs = [
        m["content"] for m in st.session_state["chat_display"] if m["role"] == "assistant"
    ]
    if len(st.session_state["chat_display"]) > 1 and assistant_msgs:
        tts_html = build_speech_synthesis_html(
            text=assistant_msgs[-1],
            language=st.session_state.get("detected_language", "English"),
            widget_id="chat_reply_tts",
        )
        st.iframe(tts_html, height=44)

    # Chat text input (submits on Enter)
    typed_message = st.chat_input(
        "Type your request in English, Roman Urdu, or Urdu (press Enter to send)...",
        key="main_chat_input",
    )
    if typed_message:
        _send_to_assistant(typed_message)
        st.rerun()


def _render_provider_cards() -> None:
    """Render clean provider cards with clickable time slots when providers are found."""
    recs: List[Dict[str, Any]] = st.session_state.get("recommendations", [])
    ctx: Dict[str, Any] = st.session_state.get("search_context", {})
    if not recs:
        return

    st.markdown("### Available Providers")
    st.caption(
        f"{len(recs)} provider(s) for **{ctx.get('service_name', 'Service')}** "
        f"in **{ctx.get('area', 'Area')}** on **{ctx.get('date', 'Selected Date')}** — "
        "click a time slot to continue."
    )

    for idx in range(0, len(recs), 2):
        row_cols = st.columns(2, gap="medium")
        for col, rec in zip(row_cols, recs[idx : idx + 2]):
            with col:
                with st.container(border=True):
                    badge = (
                        '<span class="verified-tag">✓ Verified</span>'
                        if rec.get("verified")
                        else '<span class="unverified-tag">Unverified</span>'
                    )
                    st.markdown(
                        f"**{rec['provider_name']}** {badge}",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"{rec['service_name']} · {rec['category']} · "
                        f"⭐ {rec['rating_avg']:.2f} · {rec['years_experience']} yrs exp"
                    )
                    st.markdown(
                        f"**Price:** {rec['min_price_pkr']:,} – {rec['max_price_pkr']:,} PKR  \n"
                        f"**Areas:** {', '.join(rec.get('areas_served', []))}  \n"
                        f"**Date:** {rec.get('date', '')}"
                    )

                    slots = rec.get("available_slots", [])
                    if slots:
                        slot_cols = st.columns(min(len(slots), 4))
                        for s_i, slot in enumerate(slots):
                            is_active = (
                                st.session_state.get("selected_provider_id") == rec["provider_id"]
                                and st.session_state.get("selected_slot") == slot
                            )
                            target_col = slot_cols[s_i % len(slot_cols)]
                            if target_col.button(
                                f"🕒 {slot}",
                                key=f"slot_{rec['provider_id']}_{slot}",
                                type="primary" if is_active else "secondary",
                                use_container_width=True,
                            ):
                                st.session_state["selected_provider_id"] = rec["provider_id"]
                                st.session_state["selected_slot"] = slot
                                st.session_state["last_booking_confirmation"] = None
                                st.rerun()


def _render_booking_confirmation(
    available_dates: List[str],
    all_areas: List[str],
) -> None:
    """Display booking summary and explicit confirmation once a provider/slot is selected."""
    recs: List[Dict[str, Any]] = st.session_state.get("recommendations", [])
    ctx: Dict[str, Any] = st.session_state.get("search_context", {})
    selected_pid = st.session_state.get("selected_provider_id")

    if st.session_state.get("last_booking_confirmation"):
        conf = st.session_state["last_booking_confirmation"]
        booking = conf["booking"]
        st.success(
            f"### ✅ Booking Request Saved\n"
            f"- **Request ID:** `{booking['request_id']}`\n"
            f"- **Service:** {booking['service_name']}\n"
            f"- **Provider:** {booking['provider_name']}\n"
            f"- **Area:** {booking['area']}\n"
            f"- **Date & Time:** {booking['date']} at {booking['slot']}\n"
            f"- **Price Range:** {booking['price_range_pkr']}\n"
            f"- **Status:** {booking['status']} *(Synthetic hackathon demo request)*"
        )
        conf_tts = build_speech_synthesis_html(
            text=conf["message"],
            language=st.session_state.get("detected_language", "English"),
            widget_id="confirm_booking_tts",
        )
        st.iframe(conf_tts, height=44)
        return

    if not recs or not selected_pid:
        return

    provider_map = {rec["provider_id"]: rec for rec in recs}
    if selected_pid not in provider_map:
        return
    chosen_provider = provider_map[selected_pid]

    st.markdown("### Confirm Your Booking Request")

    c1, c2, c3 = st.columns(3)
    with c1:
        default_date = ctx.get("date") or chosen_provider.get("date")
        date_opts = available_dates if available_dates else [default_date]
        d_idx = date_opts.index(default_date) if default_date in date_opts else 0
        chosen_date = st.selectbox("Date", options=date_opts, index=d_idx, key="confirm_date")

    avail_res = check_availability(selected_pid, chosen_date)
    live_slots = avail_res.get("available_slots", []) if avail_res.get("ok") else []

    with c2:
        if not live_slots:
            st.warning(f"No open slots for {chosen_provider['provider_name']} on {chosen_date}.")
            return
        cur_slot = st.session_state.get("selected_slot")
        s_idx = live_slots.index(cur_slot) if cur_slot in live_slots else 0
        chosen_slot = st.selectbox("Time Slot", options=live_slots, index=s_idx, key="confirm_slot")
        st.session_state["selected_slot"] = chosen_slot

    with c3:
        served = chosen_provider.get("areas_served", [])
        area_opts = served if served else all_areas
        req_area = ctx.get("area")
        a_idx = area_opts.index(req_area) if req_area in area_opts else 0
        chosen_area = st.selectbox("Area", options=area_opts, index=a_idx, key="confirm_area")

    customer_note = st.text_input(
        "Optional note for the provider",
        placeholder="e.g., Gate #2, call on arrival",
        key="confirm_note",
    )

    st.markdown(
        f"""
        <div class="summary-card">
            <b>Booking Summary</b><br>
            <b>Service:</b> {chosen_provider['service_name']} ({chosen_provider['category']})<br>
            <b>Provider:</b> {chosen_provider['provider_name']} ({selected_pid})<br>
            <b>Area:</b> {chosen_area}<br>
            <b>Date &amp; Time:</b> {chosen_date} at {chosen_slot}<br>
            <b>Estimated Price:</b> {chosen_provider['min_price_pkr']:,} – {chosen_provider['max_price_pkr']:,} PKR<br>
            <span style="font-size:0.84rem;color:#4A6355;">
                Note: This is a synthetic hackathon demo booking request, not a real-world appointment confirmation.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b_confirm, b_cancel, _ = st.columns([1.8, 1.0, 2.2])
    if b_confirm.button("Confirm Booking Request", type="primary", use_container_width=True):
        save_res = save_booking_request(
            provider_id=selected_pid,
            service_id=chosen_provider["service_id"],
            date=chosen_date,
            slot=chosen_slot,
            area=chosen_area,
            user_approved=True,
            customer_note=customer_note,
        )
        if save_res.get("ok"):
            st.session_state["last_booking_confirmation"] = save_res
            st.rerun()
        else:
            st.error(save_res.get("error", "Could not save booking request."))

    if b_cancel.button("Change selection", use_container_width=True):
        st.session_state["selected_provider_id"] = None
        st.session_state["selected_slot"] = None
        st.rerun()


def _render_history_tab() -> None:
    """Display saved demo booking requests in a dedicated, compact tab."""
    hist = get_booking_history()
    if not hist.get("ok"):
        st.error(hist.get("error", "Unable to read booking history."))
        return

    bookings = hist.get("bookings", [])
    if not bookings:
        st.info("You have no saved demo booking requests yet.")
        return

    st.caption(
        f"Showing {len(bookings)} saved demo booking request(s) "
        "(persisted locally in JSON; synthetic hackathon demo records)."
    )

    for item in bookings:
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            with c1:
                st.markdown(
                    f"**{item.get('service_name', 'Service')}** with **{item.get('provider_name', '')}** "
                    f"(`{item.get('provider_id', '')}`)  \n"
                    f"📍 {item.get('area', '')} · 📅 {item.get('date', '')} · 🕒 {item.get('slot', '')}  \n"
                    f"💰 {item.get('price_range_pkr', '')}"
                )
                if item.get("customer_note"):
                    st.caption(f"Note: {item['customer_note']}")
            with c2:
                st.markdown(
                    f"**ID:** `{item.get('request_id', 'N/A')}`  \n"
                    f"**Status:** {item.get('status', 'Demo Request Saved')}  \n"
                    f"<span style='font-size:0.78rem;color:#5A6F63;'>{item.get('created_at', '')}</span>",
                    unsafe_allow_html=True,
                )


def _render_how_it_works_tab() -> None:
    """Explain in simple, customer-friendly language how Sahulat AI works."""
    st.markdown("### How Sahulat AI Works")
    steps = [
        ("1. Understands your request", "Groq's language model reads your request in English, Roman Urdu, or Urdu and asks quick follow-ups if any detail is missing."),
        ("2. Transcribes voice input", "When you use the microphone, Groq Whisper converts your spoken Urdu or English request into editable text."),
        ("3. Checks real providers & slots", "Python booking tools search our provider catalog and verify real available dates and time slots."),
        ("4. You choose & approve", "You pick the provider and time slot you prefer, review the summary, and explicitly confirm before anything is saved."),
        ("5. Saves demo booking history", "Once confirmed, your request receives a unique ID and is saved in Booking History."),
    ]
    for title, desc in steps:
        with st.container(border=True):
            st.markdown(f"**{title}**  \n{desc}")
    st.caption(
        "All provider profiles, availability slots (2026-12-06 to 2026-12-12), and bookings are "
        "synthetic hackathon demo data."
    )


def main() -> None:
    """Run the redesigned Sahulat AI Streamlit application."""
    _inject_styles()
    _init_state()

    try:
        available_services = get_all_services()
        available_dates = get_available_dates()
        all_areas = get_all_areas()
    except DataLoadError as exc:
        st.error(f"Could not load service datasets: {exc}")
        st.stop()

    _render_header()

    hist_preview = get_booking_history()
    hist_count = len(hist_preview.get("bookings", [])) if hist_preview.get("ok") else 0

    tab_book, tab_history, tab_about = st.tabs(
        [
            "💬 Book a Service",
            f"📋 Booking History ({hist_count})",
            "ℹ️ How Sahulat AI Works",
        ]
    )

    with tab_book:
        _render_service_shortcuts(available_services)
        _render_chat_area()
        _render_voice_recorder()
        _render_provider_cards()
        _render_booking_confirmation(available_dates=available_dates, all_areas=all_areas)

    with tab_history:
        _render_history_tab()

    with tab_about:
        _render_how_it_works_tab()


if __name__ == "__main__":
    main()
