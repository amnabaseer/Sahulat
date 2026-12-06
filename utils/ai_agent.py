"""Groq-powered Agentic AI assistant for Sahulat AI.

Uses direct Groq SDK tool calling with openai/gpt-oss-20b (configurable via
GROQ_MODEL) to understand English, Roman Urdu, and Urdu booking requests,
call real Python tools, and recommend verified available providers.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, AuthenticationError, Groq, RateLimitError

from utils.booking_tools import (
    check_availability,
    recommend_providers,
    search_providers,
)
from utils.data_loader import (
    DataLoadError,
    get_all_areas,
    get_all_services,
    get_available_dates,
)


MAX_TOOL_ROUNDS = 5

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_providers",
            "description": (
                "Search actual service providers in providers.csv matching a service name "
                "(English, Roman Urdu, or Urdu) and a Karachi area."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "description": "Requested service (e.g., Electrician, Plumber, AC Repair, bijli wala).",
                    },
                    "area": {
                        "type": "string",
                        "description": "Karachi area or neighborhood (e.g., DHA, Clifton, Gulshan-e-Iqbal).",
                    },
                },
                "required": ["service_name", "area"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_availability",
            "description": (
                "Check actual available time slots for a specific provider_id on a date "
                "(YYYY-MM-DD or today/tomorrow/kal)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "provider_id": {
                        "type": "string",
                        "description": "Exact provider ID from providers.csv (e.g., P0037).",
                    },
                    "date": {
                        "type": "string",
                        "description": "Target date in YYYY-MM-DD format or today/tomorrow/kal.",
                    },
                },
                "required": ["provider_id", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_providers",
            "description": (
                "Search providers for a service and area, check their real availability on the requested date, "
                "and return ranked recommendations with available slots and reasons."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "description": "Requested service name in English, Roman Urdu, or Urdu.",
                    },
                    "area": {
                        "type": "string",
                        "description": "Requested Karachi area.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Requested date (YYYY-MM-DD, today, tomorrow, aaj, kal).",
                    },
                    "preferred_time": {
                        "type": "string",
                        "description": "Optional preferred time (e.g., 11:00, 3 pm).",
                    },
                },
                "required": ["service_name", "area", "date"],
            },
        },
    },
]


def detect_user_language(text: str, preferred_language: str = "Auto-detect") -> str:
    """Detect whether text is Urdu script, Roman Urdu, or English."""
    if preferred_language and preferred_language != "Auto-detect":
        return preferred_language

    if not text:
        return "English"

    # Urdu / Arabic script range check
    if re.search(r"[\u0600-\u06FF]", text):
        return "Urdu"

    roman_urdu_markers = {
        "mujhe",
        "mjhe",
        "chahiye",
        "chahie",
        "chahye",
        "kal",
        "aaj",
        "parson",
        "mein",
        "me",
        "ka",
        "ki",
        "ke",
        "ko",
        "hai",
        "hain",
        "karna",
        "karwana",
        "wala",
        "bhejo",
        "batao",
        "bataen",
        "plamber",
        "bijli",
        "safai",
        "theek",
        "kharab",
        "subah",
        "shaam",
        "dopahar",
        "baje",
        "zaroorat",
        "assalam",
        "salam",
        "shukriya",
    }
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    if words & roman_urdu_markers:
        return "Roman Urdu"

    return "English"


def build_system_prompt(
    preferred_language: str = "Auto-detect",
    detected_language: str = "English",
    data_dir: Optional[Path] = None,
) -> str:
    """Build grounded system instructions using live metadata from the dataset."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    try:
        services = ", ".join(get_all_services(data_dir))
        areas = ", ".join(get_all_areas(data_dir))
        dates = get_available_dates(data_dir)
        date_range = f"{dates[0]} to {dates[-1]}" if dates else "unknown"
    except DataLoadError:
        services = "AC Repair, Electrician, Plumber, Deep Cleaning, Carpenter, Pest Control"
        areas = "Clifton, DHA, FB Area, Gulistan-e-Johar, Gulshan-e-Iqbal, Korangi, Lyari, Malir, Nazimabad, North Nazimabad, PECHS, Saddar"
        date_range = "2026-12-06 to 2026-12-12"

    effective_lang = (
        preferred_language
        if preferred_language != "Auto-detect"
        else detected_language
    )
    if effective_lang == "Roman Urdu":
        lang_instruction = (
            "Reply in natural, polite Roman Urdu (keeping provider names, IDs, prices, and time slots clear)."
        )
    elif effective_lang == "Urdu":
        lang_instruction = (
            "Reply in polite, clear Urdu script (keeping provider IDs, prices, and time slots clearly readable)."
        )
    else:
        lang_instruction = "Reply in clear, friendly English."

    return f"""You are Sahulat AI, a helpful, honest booking assistant for everyday home, health, utility, and education services in Karachi, Pakistan.

Current date: {today_str}
Dataset availability window: {date_range}
Available services in catalog: {services}
Available Karachi areas: {areas}

{lang_instruction}

STRICT RULES:
1. Understand requests in English, Roman Urdu (e.g., "Mujhe kal DHA mein electrician chahiye"), and Urdu.
2. Before calling tools, check if you know:
   - Service (what service is needed)
   - Area (which Karachi neighborhood)
   - Date (when they want the service; if they say today/aaj or tomorrow/kal, you may pass it directly or convert using current date {today_str})
3. If service, area, or date is missing or unclear, ask a short, friendly clarification question for ONLY the missing detail(s) without calling any tools.
4. Once you have service, area, and date, ALWAYS call `recommend_providers` (or `search_providers` + `check_availability`) to get real data.
5. NEVER invent or guess provider names, provider IDs, ratings, prices, verification status, or time slots. Only report facts returned by the Python tools.
6. If tools return no matching providers or no available slots, state that clearly and suggest checking another area or date within {date_range}.
7. Present matching available providers clearly with their name, rating, verification status, experience, price range (PKR), and exact available time slots.
8. NEVER claim a booking is confirmed or saved. Let the user know they can click a provider and time slot card below to review the summary and confirm their demo booking request.
"""


def _execute_tool(
    tool_name: str,
    arguments: Dict[str, Any],
    data_dir: Optional[Path] = None,
    storage_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute a real Python booking tool and return its JSON-serializable dict."""
    if tool_name == "search_providers":
        return search_providers(
            service_name=arguments.get("service_name", ""),
            area=arguments.get("area", ""),
            data_dir=data_dir,
        )
    if tool_name == "check_availability":
        return check_availability(
            provider_id=arguments.get("provider_id", ""),
            date=arguments.get("date", ""),
            data_dir=data_dir,
            storage_path=storage_path,
        )
    if tool_name == "recommend_providers":
        return recommend_providers(
            service_name=arguments.get("service_name", ""),
            area=arguments.get("area", ""),
            date=arguments.get("date", ""),
            preferred_time=arguments.get("preferred_time", ""),
            data_dir=data_dir,
            storage_path=storage_path,
        )
    return {"ok": False, "error": f"Unknown tool '{tool_name}'."}


def run_booking_agent(
    user_message: str,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    preferred_language: str = "Auto-detect",
    client: Optional[Any] = None,
    data_dir: Optional[Path] = None,
    storage_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one turn of the Groq tool-calling booking agent.

    Returns a structured dictionary with the assistant reply, detected language,
    recommendations from real tool outputs, and updated conversation history.
    """
    load_dotenv()

    cleaned_input = str(user_message or "").strip()
    if not cleaned_input:
        return {
            "ok": False,
            "reply": "Please enter or speak a booking request first.",
            "error": "Empty user message.",
            "language": "English",
            "recommendations": [],
            "search_context": {},
            "tool_calls_made": [],
            "updated_messages": conversation_history or [],
        }

    detected_lang = detect_user_language(cleaned_input, preferred_language)

    if client is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            return {
                "ok": False,
                "reply": (
                    "Groq API key is missing or not configured. Please add your valid "
                    "GROQ_API_KEY in the .env file to enable AI chat."
                ),
                "error": "Missing GROQ_API_KEY.",
                "language": detected_lang,
                "recommendations": [],
                "search_context": {},
                "tool_calls_made": [],
                "updated_messages": conversation_history or [],
            }
        client = Groq(api_key=api_key)

    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

    # Build message list for this turn without mutating caller's list directly
    history = list(conversation_history or [])
    system_prompt = build_system_prompt(
        preferred_language=preferred_language,
        detected_language=detected_lang,
        data_dir=data_dir,
    )
    messages_for_api: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages_for_api.extend(history)
    user_msg = {"role": "user", "content": cleaned_input}
    messages_for_api.append(user_msg)

    latest_recommendations: List[Dict[str, Any]] = []
    search_context: Dict[str, Any] = {}
    searched_providers_map: Dict[str, Dict[str, Any]] = {}
    availability_map: Dict[str, Dict[str, Any]] = {}
    tool_calls_made: List[Dict[str, Any]] = []
    new_turn_messages: List[Dict[str, Any]] = [user_msg]

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = client.chat.completions.create(
                model=model_name,
                messages=messages_for_api,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
                temperature=0.2,
            )
            assistant_msg = response.choices[0].message
            tool_calls = getattr(assistant_msg, "tool_calls", None) or []

            if not tool_calls:
                reply_text = (assistant_msg.content or "").strip()
                if not reply_text:
                    reply_text = "I checked your request, but could not generate a response. Please try again."
                assistant_record = {"role": "assistant", "content": reply_text}
                new_turn_messages.append(assistant_record)
                return {
                    "ok": True,
                    "reply": reply_text,
                    "error": None,
                    "language": detected_lang,
                    "recommendations": latest_recommendations,
                    "search_context": search_context,
                    "tool_calls_made": tool_calls_made,
                    "updated_messages": history + new_turn_messages,
                }

            # Append assistant tool_call request message
            assistant_tool_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages_for_api.append(assistant_tool_msg)
            new_turn_messages.append(assistant_tool_msg)

            # Execute each requested Python tool genuinely
            for tc in tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    tool_result = {
                        "ok": False,
                        "error": f"Invalid arguments passed to {fn_name}.",
                    }
                    parsed_args = {}
                else:
                    tool_result = _execute_tool(
                        fn_name,
                        parsed_args,
                        data_dir=data_dir,
                        storage_path=storage_path,
                    )

                tool_calls_made.append(
                    {
                        "tool": fn_name,
                        "arguments": parsed_args,
                        "ok": bool(tool_result.get("ok")),
                    }
                )

                # Capture structured recommendations and search context for UI cards
                if fn_name == "recommend_providers" and tool_result.get("ok"):
                    latest_recommendations = tool_result.get("recommendations", [])
                    service_info = tool_result.get("service") or {}
                    search_context = {
                        "service_id": service_info.get("service_id", ""),
                        "service_name": service_info.get("service_name", parsed_args.get("service_name", "")),
                        "area": tool_result.get("area", parsed_args.get("area", "")),
                        "date": tool_result.get("date", parsed_args.get("date", "")),
                        "preferred_slot": tool_result.get("preferred_slot", ""),
                    }
                elif fn_name == "search_providers" and tool_result.get("ok"):
                    service_info = tool_result.get("service") or {}
                    search_context = {
                        "service_id": service_info.get("service_id", ""),
                        "service_name": service_info.get("service_name", parsed_args.get("service_name", "")),
                        "area": tool_result.get("area", parsed_args.get("area", "")),
                        "date": search_context.get("date", ""),
                    }
                    for p in tool_result.get("providers", []):
                        searched_providers_map[p["provider_id"]] = p
                elif fn_name == "check_availability" and tool_result.get("ok"):
                    pid = tool_result.get("provider_id", "")
                    if pid:
                        availability_map[pid] = tool_result
                        if not search_context.get("date") and tool_result.get("date"):
                            search_context["date"] = tool_result.get("date", "")
                    if searched_providers_map and not latest_recommendations:
                        assembled = []
                        for p_id, prov in searched_providers_map.items():
                            av = availability_map.get(p_id)
                            if av and av.get("available_slots"):
                                assembled.append(
                                    {
                                        **prov,
                                        "requested_area": search_context.get("area", ""),
                                        "date": av.get("date", ""),
                                        "available_slots": av["available_slots"],
                                        "matches_preferred_time": False,
                                    }
                                )
                        if assembled:
                            latest_recommendations = assembled

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": fn_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                }
                messages_for_api.append(tool_msg)
                new_turn_messages.append(tool_msg)

        # Fallback if max tool rounds reached without final assistant text
        fallback_reply = (
            "I finished checking the provider records, please review the recommendations "
            "or ask a follow-up question."
        )
        new_turn_messages.append({"role": "assistant", "content": fallback_reply})
        return {
            "ok": True,
            "reply": fallback_reply,
            "error": None,
            "language": detected_lang,
            "recommendations": latest_recommendations,
            "search_context": search_context,
            "tool_calls_made": tool_calls_made,
            "updated_messages": history + new_turn_messages,
        }

    except AuthenticationError:
        err_msg = "Authentication failed with Groq API. Please verify your GROQ_API_KEY in .env."
    except RateLimitError:
        err_msg = "Groq API rate limit reached. Please wait a moment and try again."
    except APIConnectionError:
        err_msg = "Could not connect to Groq API. Please check your internet connection and try again."
    except APIError as exc:
        err_msg = f"Groq API returned an error: {getattr(exc, 'message', 'Service unavailable')}."
    except Exception as exc:
        err_msg = f"Unexpected AI agent error: {exc}"

    return {
        "ok": False,
        "reply": err_msg,
        "error": err_msg,
        "language": detected_lang,
        "recommendations": latest_recommendations,
        "search_context": search_context,
        "tool_calls_made": tool_calls_made,
        "updated_messages": history,
    }
