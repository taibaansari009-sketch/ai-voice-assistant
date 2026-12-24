import os
import io
import asyncio
import hashlib

import streamlit as st
import speech_recognition as sr
import edge_tts

from google import genai
from google.genai import types
from dotenv import load_dotenv

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

st.set_page_config(
    page_title="AI Voice Assistant",
    page_icon="🎙️",
    layout="wide"
)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Streamlit Cloud secrets support
if not GEMINI_API_KEY:
    try:
        GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    except Exception:
        GEMINI_API_KEY = None

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None

if "last_processed_audio" not in st.session_state:
    st.session_state.last_processed_audio = None


# -------------------------------------------------
# SPEECH TO TEXT
# -------------------------------------------------

def transcribe_audio(audio_bytes, lang_code):

    recognizer = sr.Recognizer()

    try:
        audio_file = io.BytesIO(audio_bytes)

        with sr.AudioFile(audio_file) as source:
            st.info("🎧 Processing your recording...")
            audio_data = recognizer.record(source)

        text_output = recognizer.recognize_google(
            audio_data,
            language=lang_code
        )

        return text_output

    except sr.UnknownValueError:
        st.warning("Could not understand your speech. Please try again.")

    except sr.RequestError as e:
        st.error(f"Speech recognition connection error: {e}")

    except Exception as e:
        st.error(f"Audio processing error: {e}")

    return None


# -------------------------------------------------
# GEMINI AI RESPONSE
# -------------------------------------------------

def generate_response(user_text, system_instruction):

    if not client:
        st.error("Gemini API key is missing.")
        return None

    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.6
            )
        )

        return response.text

    except Exception as e:
        st.error(f"Gemini API Error: {e}")
        return None


# -------------------------------------------------
# TEXT TO SPEECH
# -------------------------------------------------

async def text_to_speech_edge(ai_text, voice_name):

    try:
        clean_text = (
            ai_text.replace("**", "")
            .replace("*", "")
            .replace("`", "")
            .strip()
        )

        if not clean_text:
            clean_text = "I am processing your request."

        communicate = edge_tts.Communicate(
            clean_text,
            voice_name
        )

        audio_chunks = []

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])

        return b"".join(audio_chunks)

    except Exception as e:
        st.error(f"Voice synthesis error: {e}")
        return None


# -------------------------------------------------
# CHAT EXPORT
# -------------------------------------------------

def export_chat_logs():

    log_dump = "=== AI VOICE ASSISTANT LOGS ===\n\n"

    for idx, chat in enumerate(
        reversed(st.session_state.chat_history)
    ):
        log_dump += f"[{idx + 1}]\n"
        log_dump += f"User: {chat['user']}\n"
        log_dump += f"AI: {chat['ai']}\n\n"

    return log_dump


# -------------------------------------------------
# LANGUAGE AND VOICE REGISTRY
# -------------------------------------------------

VOICE_REGISTRY = {
    "English (US)": (
        "en-US",
        "en-US-BrianNeural",
        "en-US-EmmaNeural"
    ),

    "Hindi (हिन्दी)": (
        "hi-IN",
        "hi-IN-MadhurNeural",
        "hi-IN-SwaraNeural"
    ),

    "Marathi (मराठी)": (
        "mr-IN",
        "mr-IN-ManoharNeural",
        "mr-IN-AarohiNeural"
    ),

    "Spanish (Español)": (
        "es-ES",
        "es-ES-AlvaroNeural",
        "es-ES-ElviraNeural"
    ),

    "French (Français)": (
        "fr-FR",
        "fr-FR-RemyNeural",
        "fr-FR-DeniseNeural"
    )
}


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings Panel")

    selected_lang = st.selectbox(
        "🌐 Select Language",
        list(VOICE_REGISTRY.keys())
    )

    lang_code, male_voice, female_voice = (
        VOICE_REGISTRY[selected_lang]
    )

    st.subheader("👤 Voice Persona")

    gender_selection = st.radio(
        "Select Assistant Voice Gender:",
        ["Female 👩", "Male 👨"]
    )

    chosen_voice = (
        male_voice if "Male" in gender_selection
        else female_voice
    )

    st.divider()

    st.subheader("💾 File Operations")

    if st.session_state.chat_history:

        st.download_button(
            "Download Chat Logs (.txt)",
            data=export_chat_logs(),
            file_name="voice_assistant_history.txt",
            mime="text/plain"
        )

    if st.button("🗑️ Clear App Memory", use_container_width=True):

        st.session_state.chat_history = []
        st.session_state.latest_audio = None
        st.session_state.last_processed_audio = None

        st.rerun()


# -------------------------------------------------
# MAIN APPLICATION
# -------------------------------------------------

st.title("🎙️ Advanced AI Voice Assistant")

st.write(
    f"Status: Ready to chat in **{selected_lang}** "
    f"using a **{gender_selection}** voice."
)

if not client:
    st.error("Please configure your GEMINI_API_KEY.")

col1, col2 = st.columns([2, 3])


# -------------------------------------------------
# AUDIO RECORDING
# -------------------------------------------------

with col1:

    st.subheader("🎛️ Interaction Hub")

    st.write("Record your voice using the button below.")

    audio_value = st.audio_input(
        "🎤 Start Recording",
        key="voice_recorder"
    )

    if audio_value is not None:

        audio_bytes = audio_value.getvalue()

        audio_hash = hashlib.sha256(
            audio_bytes
        ).hexdigest()

        if audio_hash != st.session_state.last_processed_audio:

            st.session_state.last_processed_audio = audio_hash

            with st.spinner("Transcribing your voice..."):

                user_speech = transcribe_audio(
                    audio_bytes,
                    lang_code
                )

            if user_speech:

                st.success("Speech recognized!")

                st.markdown(
                    f"**You said:** {user_speech}"
                )

                system_instruction = (
                    f"You are a helpful conversational AI assistant. "
                    f"Respond naturally in the language matching "
                    f"this language code: {lang_code}. "
                    f"Keep responses concise, ideally 1-2 sentences."
                )

                with st.spinner("Gemini is thinking..."):

                    ai_reply = generate_response(
                        user_speech,
                        system_instruction
                    )

                if ai_reply:

                    with st.spinner("Generating AI voice..."):

                        try:
                            audio_result = asyncio.run(
                                text_to_speech_edge(
                                    ai_reply,
                                    chosen_voice
                                )
                            )

                        except Exception as e:
                            st.error(f"Audio error: {e}")
                            audio_result = None

                    st.session_state.latest_audio = audio_result

                    st.session_state.chat_history.insert(
                        0,
                        {
                            "user": user_speech,
                            "ai": ai_reply
                        }
                    )

                    st.rerun()


    # AUDIO PLAYER

    if st.session_state.latest_audio:

        st.subheader("🔊 AI Voice Response")

        st.audio(
            st.session_state.latest_audio,
            format="audio/mp3",
            autoplay=True
        )


# -------------------------------------------------
# CHAT HISTORY
# -------------------------------------------------

with col2:

    st.subheader("💬 Conversation Logs")

    if not st.session_state.chat_history:

        st.info(
            "No messages yet. Record your voice to begin."
        )

    else:

        for chat in st.session_state.chat_history:

            with st.chat_message("user"):
                st.write(chat["user"])

            with st.chat_message("assistant"):
                st.write(chat["ai"])