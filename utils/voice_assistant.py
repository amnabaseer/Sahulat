"""Voice input (Groq Whisper) and browser speech synthesis output for Sahulat AI."""

import html
import io
import json
import os
import re
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, AuthenticationError, Groq, RateLimitError


def transcribe_audio(
    audio_bytes: bytes,
    file_name: str = "recording.wav",
    language_hint: str = "Auto-detect",
    client: Optional[Any] = None,
) -> Dict[str, Any]:
    """Transcribe recorded audio bytes using Groq whisper-large-v3-turbo."""
    load_dotenv()

    if not audio_bytes or len(audio_bytes) < 100:
        return {
            "ok": False,
            "text": "",
            "error": "No audio detected. Please record a short message and try again.",
        }

    if client is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key == "your_groq_api_key_here":
            return {
                "ok": False,
                "text": "",
                "error": "Groq API key is missing. Add GROQ_API_KEY in .env to use voice transcription.",
            }
        client = Groq(api_key=api_key)

    whisper_model = (
        os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo").strip()
        or "whisper-large-v3-turbo"
    )

    lang_map = {
        "English": "en",
        "Urdu": "ur",
    }
    lang_code = lang_map.get(language_hint)

    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = file_name or "recording.wav"

    request_kwargs: Dict[str, Any] = {
        "file": (audio_file.name, audio_file.getvalue()),
        "model": whisper_model,
        "temperature": 0.0,
        "prompt": (
            "Sahulat AI booking request in English, Roman Urdu, or Urdu. "
            "Karachi areas: DHA, Clifton, PECHS, Gulshan-e-Iqbal, Gulistan-e-Johar, "
            "North Nazimabad, Nazimabad, FB Area, Saddar, Malir, Korangi, Lyari. "
            "Services: Electrician, Plumber, AC Repair, Deep Cleaning, Carpenter, Pest Control."
        ),
    }
    if lang_code:
        request_kwargs["language"] = lang_code

    try:
        transcription = client.audio.transcriptions.create(**request_kwargs)
        text = getattr(transcription, "text", str(transcription)).strip()
        if not text:
            return {
                "ok": False,
                "text": "",
                "error": "Speech was too quiet or unclear to transcribe. Please speak clearly or type your request.",
            }
        return {"ok": True, "text": text, "error": None}
    except AuthenticationError:
        err = "Groq authentication failed. Please check GROQ_API_KEY in .env."
    except RateLimitError:
        err = "Groq Whisper rate limit reached. Please wait a moment and try again."
    except APIConnectionError:
        err = "Network error connecting to Groq Whisper. You can still type your request below."
    except APIError as exc:
        err = f"Speech recognition failed: {getattr(exc, 'message', 'API error')}."
    except Exception as exc:
        err = f"Unexpected transcription error: {exc}"

    return {"ok": False, "text": "", "error": err}


def _clean_text_for_speech(text: str) -> str:
    """Remove markdown formatting so spoken output sounds clean and natural."""
    cleaned = re.sub(r"[*_`#>]+", " ", str(text or ""))
    cleaned = re.sub(r"\|", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_speech_synthesis_html(
    text: str,
    language: str = "English",
    widget_id: str = "sahulat_tts",
) -> str:
    """Return HTML/JS for a Browser Speech Synthesis button with honest fallback."""
    spoken_text = _clean_text_for_speech(text)
    safe_json_text = json.dumps(spoken_text)
    safe_lang = json.dumps(language)
    safe_id = html.escape(widget_id)

    return f"""
    <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                display: flex; align-items: center; gap: 8px; flex-wrap: wrap; padding: 2px 0;">
      <button id="{safe_id}_play" type="button"
        style="background:#145A32;color:#ffffff;border:none;border-radius:8px;padding:6px 13px;
               font-size:12.5px;font-weight:600;cursor:pointer;">
        🔊 Speak response
      </button>
      <button id="{safe_id}_stop" type="button"
        style="background:#F4F8F5;color:#14241B;border:1px solid #C5DDD0;border-radius:8px;
               padding:6px 12px;font-size:12.5px;font-weight:500;cursor:pointer;">
        ⏹ Stop speaking
      </button>
      <span id="{safe_id}_status" style="font-size:12px;color:#476052;"></span>
    </div>
    <script>
      (function() {{
        const textToSpeak = {safe_json_text};
        const targetLang = {safe_lang};
        const playBtn = document.getElementById("{safe_id}_play");
        const stopBtn = document.getElementById("{safe_id}_stop");
        const statusEl = document.getElementById("{safe_id}_status");

        if (!('speechSynthesis' in window) || typeof SpeechSynthesisUtterance === 'undefined') {{
          playBtn.disabled = true;
          playBtn.style.opacity = '0.5';
          statusEl.textContent = "Speech output is unavailable in this browser. Text response is shown above.";
          return;
        }}

        let cachedVoices = window.speechSynthesis.getVoices() || [];
        if ('onvoiceschanged' in window.speechSynthesis) {{
          window.speechSynthesis.onvoiceschanged = function() {{
            cachedVoices = window.speechSynthesis.getVoices() || [];
          }};
        }}

        function pickVoice(voices, langMode) {{
          if (!voices || voices.length === 0) return null;
          if (langMode === "Urdu") {{
            return voices.find(v => v.lang && v.lang.toLowerCase().startsWith("ur")) || null;
          }}
          return (
            voices.find(v => v.lang && v.lang.toLowerCase() === "en-pk") ||
            voices.find(v => v.lang && v.lang.toLowerCase().startsWith("en-gb")) ||
            voices.find(v => v.lang && v.lang.toLowerCase().startsWith("en-us")) ||
            voices.find(v => v.lang && v.lang.toLowerCase().startsWith("en")) ||
            voices[0]
          );
        }}

        playBtn.addEventListener("click", function() {{
          if (!textToSpeak) {{
            statusEl.textContent = "No response text to speak.";
            return;
          }}
          window.speechSynthesis.cancel();
          const voices = window.speechSynthesis.getVoices();
          const availableVoices = (voices && voices.length) ? voices : cachedVoices;
          const selectedVoice = pickVoice(availableVoices, targetLang);

          if (targetLang === "Urdu" && !selectedVoice) {{
            statusEl.textContent = "Urdu voice is not installed in this browser. Please read the text response above.";
            return;
          }}

          const utterance = new SpeechSynthesisUtterance(textToSpeak);
          if (selectedVoice) {{
            utterance.voice = selectedVoice;
            utterance.lang = selectedVoice.lang;
          }} else {{
            utterance.lang = targetLang === "Urdu" ? "ur-PK" : "en-US";
          }}
          utterance.rate = 1.0;

          utterance.onstart = function() {{
            statusEl.textContent = "Speaking...";
          }};
          utterance.onend = function() {{
            statusEl.textContent = "Done.";
          }};
          utterance.onerror = function() {{
            statusEl.textContent = "Could not play audio here. Text response remains available above.";
          }};

          window.speechSynthesis.speak(utterance);
        }});

        stopBtn.addEventListener("click", function() {{
          if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            statusEl.textContent = "Stopped.";
          }}
        }});
      }})();
    </script>
    """

