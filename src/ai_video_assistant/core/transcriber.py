from dotenv import load_dotenv
import whisper
import os

load_dotenv()

# =========================================================
# CONFIGURATION
# =========================================================

WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    "small"
)

_model = None


# =========================================================
# WHISPER MODEL
# =========================================================

def load_model():

    global _model

    if _model is None:

        print(
            f"Loading Whisper model: {WHISPER_MODEL} ..."
        )

        _model = whisper.load_model(
            WHISPER_MODEL
        )

        print("Whisper model loaded.")

    return _model


# =========================================================
# WHISPER TRANSCRIPTION
# =========================================================

def transcribe_chunk_whisper(
    chunk_path: str,
    language: str = "english"
) -> str:

    model = load_model()

    # Whisper's language parameter expects values such as
    # "en" for English. For Hinglish, we use English because
    # Hinglish is Hindi/Urdu spoken/written using English
    # letters and Whisper's English transcription is suitable.
    whisper_language = "en"

    result = model.transcribe(
        chunk_path,
        task="transcribe",
        language=whisper_language
    )

    return result["text"]


# =========================================================
# TRANSCRIBE ONE CHUNK
# =========================================================

def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    return transcribe_chunk_whisper(
        chunk_path,
        language
    )


# =========================================================
# TRANSCRIBE ALL CHUNKS
# =========================================================

def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    full_transcript = ""

    print(
        "Using Whisper for transcription."
    )

    print(
        f"Language: {language}"
    )

    for i, chunk in enumerate(chunks):

        print(
            f"Transcribing chunk "
            f"{i + 1}/{len(chunks)}..."
        )

        text = transcribe_chunk(
            chunk,
            language
        )

        full_transcript += (
            text + " "
        )

    print(
        "Transcription complete."
    )

    return full_transcript.strip()