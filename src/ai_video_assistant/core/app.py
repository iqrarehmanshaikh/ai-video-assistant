import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

# ============================================================
# PATH SETUP
# ============================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ============================================================
# IMPORTS
# ============================================================

from ai_video_assistant.utils.audio_processor import process_input
from ai_video_assistant.core.transcriber import transcribe_all
from ai_video_assistant.core.summarizer import summarize, generate_title
from ai_video_assistant.core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions,
)
from ai_video_assistant.core.rag_engine import (
    build_rag_chain,
    ask_question,
)

# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# SESSION STATE
# ============================================================

if "result" not in st.session_state:
    st.session_state.result = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "source_type" not in st.session_state:
    st.session_state.source_type = None

if "language" not in st.session_state:
    st.session_state.language = "english"


# ============================================================
# PIPELINE
# ============================================================

def run_pipeline(source: str, language: str = "english") -> dict:

    # --------------------------------------------------------
    # 1. Audio processing
    # --------------------------------------------------------

    chunks = process_input(source)

    if not chunks:
        raise RuntimeError(
            "No audio chunks were created."
        )

    # --------------------------------------------------------
    # 2. Transcription
    # --------------------------------------------------------

    transcript = transcribe_all(
        chunks,
        language,
    )

    if not transcript:
        raise RuntimeError(
            "Transcription returned empty text."
        )

    # --------------------------------------------------------
    # 3. Title
    # --------------------------------------------------------

    title = generate_title(
        transcript
    )

    # --------------------------------------------------------
    # 4. Summary
    # --------------------------------------------------------

    summary = summarize(
        transcript
    )

    # --------------------------------------------------------
    # 5. Extract insights
    # --------------------------------------------------------

    action_items = extract_action_items(
        transcript
    )

    key_decisions = extract_key_decisions(
        transcript
    )

    open_questions = extract_questions(
        transcript
    )

    # --------------------------------------------------------
    # 6. RAG
    # --------------------------------------------------------

    rag_chain = build_rag_chain(
        transcript
    )

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": key_decisions,
        "open_questions": open_questions,
        "rag_chain": rag_chain,
    }


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🎬 AI Video Assistant")
    st.caption("Meeting Intelligence")

    st.divider()

    st.subheader("Input")

    source_type = st.radio(
        "Choose video source",
        [
            "📁 Upload Video",
            "🔗 YouTube URL",
        ],
    )

    language = st.selectbox(
        "Transcript language",
        [
            "english",
            "hinglish",
        ],
    )

    uploaded_file = None
    youtube_url = ""

    # --------------------------------------------------------
    # Upload
    # --------------------------------------------------------

    if source_type == "📁 Upload Video":

        uploaded_file = st.file_uploader(
            "Upload your video",
            type=[
                "mp4",
                "mov",
                "mkv",
                "avi",
                "webm",
                "m4v",
            ],
        )

    # --------------------------------------------------------
    # YouTube
    # --------------------------------------------------------

    else:

        youtube_url = st.text_input(
            "YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
        )

    st.divider()

    analyse = st.button(
        "⚡ Analyse Video",
        use_container_width=True,
        type="primary",
    )

    st.divider()

    st.caption("Pipeline")

    st.write("🔊 Audio processing")
    st.write("📝 Whisper transcription")
    st.write("🏷️ Title generation")
    st.write("📋 Summarisation")
    st.write("🔎 Insight extraction")
    st.write("🧠 RAG chat")


# ============================================================
# HEADER
# ============================================================

st.title("🎬 AI Video Assistant")

st.caption(
    "Upload a video or paste a YouTube URL to get "
    "transcription, summary, decisions, action items "
    "and AI-powered chat."
)

st.divider()


# ============================================================
# ANALYSE BUTTON
# ============================================================

if analyse:

    source = None
    temp_path = None

    # --------------------------------------------------------
    # UPLOAD VIDEO
    # --------------------------------------------------------

    if source_type == "📁 Upload Video":

        if uploaded_file is None:

            st.warning(
                "⚠️ Please upload a video first."
            )

            st.stop()

        try:

            suffix = os.path.splitext(
                uploaded_file.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix,
            ) as tmp:

                tmp.write(
                    uploaded_file.getbuffer()
                )

                temp_path = tmp.name

            source = temp_path

        except Exception as e:

            st.error(
                f"Could not save uploaded video: {e}"
            )

            st.stop()

    # --------------------------------------------------------
    # YOUTUBE
    # --------------------------------------------------------

    else:

        if not youtube_url.strip():

            st.warning(
                "⚠️ Please enter a YouTube URL."
            )

            st.stop()

        source = youtube_url.strip()

    # --------------------------------------------------------
    # RESET OLD RESULT
    # --------------------------------------------------------

    st.session_state.result = None
    st.session_state.chat_history = []

    # --------------------------------------------------------
    # RUN PIPELINE
    # --------------------------------------------------------

    try:

        with st.status(
            "🎬 Analysing video...",
            expanded=True,
        ) as status:

            st.write("🔊 Processing audio...")

            result = run_pipeline(
                source,
                language,
            )

            st.write("📝 Transcription completed.")
            st.write("📋 Summary generated.")
            st.write("🔎 Insights extracted.")
            st.write("🧠 RAG chat ready.")

            status.update(
                label="✅ Analysis complete!",
                state="complete",
                expanded=False,
            )

        st.session_state.result = result
        st.session_state.source_type = source_type
        st.session_state.language = language

        st.success(
            "Video analysed successfully!"
        )

    except Exception as e:

        st.error(
            "❌ Something went wrong while analysing the video."
        )

        st.exception(e)

    finally:

        if (
            temp_path
            and os.path.exists(temp_path)
        ):

            try:

                os.remove(temp_path)

            except OSError:

                pass


# ============================================================
# RESULTS
# ============================================================

if st.session_state.result:

    result = st.session_state.result

    # --------------------------------------------------------
    # TITLE
    # --------------------------------------------------------

    st.header(
        "📌 " + str(result["title"])
    )

    st.caption(
        f"Source: {st.session_state.source_type}"
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Status",
            "Ready",
        )

    with col2:
        st.metric(
            "Language",
            st.session_state.language.title(),
        )

    with col3:
        st.metric(
            "Insights",
            "3",
        )

    with col4:
        st.metric(
            "AI Chat",
            "Enabled",
        )

    st.divider()

    # --------------------------------------------------------
    # TABS
    # --------------------------------------------------------

    overview_tab, transcript_tab, chat_tab = st.tabs(
        [
            "✨ Overview",
            "📝 Transcript",
            "💬 Ask Meeting",
        ]
    )

    # ========================================================
    # OVERVIEW
    # ========================================================

    with overview_tab:

        st.subheader("📋 Summary")

        st.write(
            result["summary"]
        )

        st.divider()

        col1, col2 = st.columns(2)

        # ----------------------------------------------------
        # DECISIONS
        # ----------------------------------------------------

        with col1:

            st.subheader(
                "🔑 Key Decisions"
            )

            st.write(
                result["key_decisions"]
            )

        # ----------------------------------------------------
        # ACTION ITEMS
        # ----------------------------------------------------

        with col2:

            st.subheader(
                "✅ Action Items"
            )

            st.write(
                result["action_items"]
            )

        st.divider()

        st.subheader(
            "❓ Open Questions"
        )

        st.write(
            result["open_questions"]
        )

    # ========================================================
    # TRANSCRIPT
    # ========================================================

    with transcript_tab:

        st.subheader(
            "📝 Full Transcript"
        )

        st.text_area(
            "Transcript",
            value=result["transcript"],
            height=500,
            label_visibility="collapsed",
        )

        st.download_button(
            label="⬇️ Download Transcript",
            data=result["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )

    # ========================================================
    # CHAT
    # ========================================================

    with chat_tab:

        st.subheader(
            "💬 Chat with your meeting"
        )

        if not st.session_state.chat_history:

            st.info(
                "Ask anything about the video."
            )

        # ----------------------------------------------------
        # DISPLAY HISTORY
        # ----------------------------------------------------

        for message in st.session_state.chat_history:

            with st.chat_message(
                message["role"]
            ):

                st.write(
                    message["content"]
                )

        # ----------------------------------------------------
        # USER QUESTION
        # ----------------------------------------------------

        question = st.chat_input(
            "Ask something about your meeting..."
        )

        if question:

            st.session_state.chat_history.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            with st.chat_message("user"):

                st.write(
                    question
                )

            with st.chat_message("assistant"):

                with st.spinner(
                    "Thinking..."
                ):

                    try:

                        answer = ask_question(
                            result["rag_chain"],
                            question,
                        )

                    except Exception as e:

                        answer = (
                            f"Sorry, I couldn't answer "
                            f"that question.\n\nError: {e}"
                        )

                st.write(
                    answer
                )

            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": answer,
                }
            )

        # ----------------------------------------------------
        # CLEAR CHAT
        # ----------------------------------------------------

        if st.session_state.chat_history:

            if st.button(
                "🗑️ Clear Chat"
            ):

                st.session_state.chat_history = []

                st.rerun()


# ============================================================
# EMPTY STATE
# ============================================================

else:

    st.info(
        "🎬 Ready to analyse. "
        "Choose **Upload Video** or **YouTube URL** "
        "from the sidebar."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "📁 Upload Video"
        )

        st.write(
            "Upload MP4, MOV, MKV, AVI, WEBM or M4V."
        )

    with col2:

        st.subheader(
            "🔗 YouTube"
        )

        st.write(
            "Paste a YouTube video URL and analyse it."
        )