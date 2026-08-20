import os
import yt_dlp
from pydub import AudioSegment


# ============================================================
# DOWNLOAD DIRECTORY
# ============================================================

download_dir = "downloads"
os.makedirs(download_dir, exist_ok=True)


# ============================================================
# DOWNLOAD YOUTUBE AUDIO
# ============================================================

def download_youtube_audio(url: str) -> str:
    """
    Download YouTube audio and convert it to WAV.
    """

    url = url.strip()

    if url.startswith("URL:"):
        url = url[4:].strip()

    print()
    print("Starting YouTube download...")
    print(f"URL: {url}")
    print()

    output_path = os.path.join(
        download_dir,
        "%(id)s.%(ext)s"
    )

    ydl_opts = {
        # Explicitly use the audio format we tested successfully
        "format": "251",

        # Save inside downloads folder
        "outtmpl": output_path,

        # Never download a playlist
        "noplaylist": True,

        # Convert downloaded WebM audio to WAV
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],

        # Keep yt-dlp's normal YouTube request configuration.
        # Do NOT override User-Agent or other headers.

        "quiet": False,
        "ignoreerrors": False,
    }

    try:

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            info = ydl.extract_info(
                url,
                download=True
            )

            if info is None:
                raise RuntimeError(
                    "Could not extract YouTube video information."
                )

            filename = ydl.prepare_filename(info)

            # FFmpegExtractAudio converts .webm -> .wav
            wav_path = (
                os.path.splitext(filename)[0]
                + ".wav"
            )

        # ----------------------------------------------------
        # FALLBACK: search for WAV by video ID
        # ----------------------------------------------------

        if not os.path.exists(wav_path):

            video_id = info.get("id")

            if video_id:

                for file in os.listdir(download_dir):

                    if (
                        file.startswith(video_id)
                        and file.lower().endswith(".wav")
                    ):
                        wav_path = os.path.join(
                            download_dir,
                            file
                        )
                        break

            if not os.path.exists(wav_path):
                raise FileNotFoundError(
                    "YouTube audio was downloaded, "
                    "but the WAV file could not be found."
                )

        print()
        print("YouTube audio downloaded successfully.")
        print(f"WAV file: {wav_path}")
        print()

        return wav_path

    except yt_dlp.utils.DownloadError as e:

        print()
        print("YouTube download failed.")
        print(f"Error: {e}")
        print()

        raise

    except Exception as e:

        print()
        print(
            "Unexpected error while downloading "
            "YouTube audio."
        )
        print(f"Error: {e}")
        print()

        raise

# ============================================================
# CONVERT LOCAL FILE TO WAV
# ============================================================

def convert_to_wav(input_path: str) -> str:
    """
    Convert any local audio/video file to WAV.

    Output:
        Mono
        16 kHz
        WAV
    """

    input_path = input_path.strip()

    # Remove "URL:" if accidentally passed here
    if input_path.startswith("URL:"):
        input_path = input_path[4:].strip()

    # Check file exists
    if not os.path.isfile(input_path):

        raise FileNotFoundError(
            f"Input file not found:\n{input_path}"
        )

    print()
    print("Converting local file to WAV...")
    print(f"Input: {input_path}")
    print()

    # Output filename
    output_path = (
        os.path.splitext(input_path)[0]
        + "_converted.wav"
    )

    try:

        # Load audio/video
        audio = AudioSegment.from_file(
            input_path
        )

        # Convert to mono 16 kHz
        audio = (
            audio
            .set_channels(1)
            .set_frame_rate(16000)
        )

        # Export WAV
        audio.export(
            output_path,
            format="wav"
        )

        print()
        print("WAV conversion completed.")
        print(f"Output: {output_path}")
        print()

        return output_path

    except Exception as e:

        print()
        print("Error while converting file to WAV.")
        print(f"Error: {e}")
        print()

        raise


# ============================================================
# CHUNK AUDIO
# ============================================================

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = 10
) -> list:
    """
    Split WAV audio into chunks.

    Default:
        10 minutes per chunk.
    """

    # Check WAV exists
    if not os.path.isfile(wav_path):

        raise FileNotFoundError(
            f"WAV file not found:\n{wav_path}"
        )

    print()
    print("Loading audio for chunking...")
    print(f"File: {wav_path}")
    print()

    try:

        # Load WAV
        audio = AudioSegment.from_wav(
            wav_path
        )

        # Convert minutes to milliseconds
        chunk_ms = (
            chunk_minutes
            * 60
            * 1000
        )

        chunks = []

        # Split audio
        for i, start in enumerate(
            range(
                0,
                len(audio),
                chunk_ms
            )
        ):

            chunk = audio[
                start:start + chunk_ms
            ]

            chunk_path = (
                f"{wav_path}_chunk_{i}.wav"
            )

            # Export chunk
            chunk.export(
                chunk_path,
                format="wav"
            )

            chunks.append(
                chunk_path
            )

            print(
                f"Created chunk {i + 1}: "
                f"{chunk_path}"
            )

        print()
        print(
            f"Total chunks created: {len(chunks)}"
        )
        print()

        return chunks

    except Exception as e:

        print()
        print("Error while chunking audio.")
        print(f"Error: {e}")
        print()

        raise


# ============================================================
# PROCESS INPUT
# ============================================================

def process_input(source: str) -> list:
    """
    Process either:

    1. YouTube URL
    2. Local audio/video file

    Then:
        Download/convert to WAV
        ↓
        Split into chunks
        ↓
        Return chunk paths
    """

    # Remove spaces
    source = source.strip()

    # --------------------------------------------------------
    # HANDLE "URL: https://..."
    # --------------------------------------------------------

    if source.startswith("URL:"):

        print(
            "Removing URL prefix..."
        )

        source = source[4:].strip()

    # --------------------------------------------------------
    # CHECK WHETHER INPUT IS A URL
    # --------------------------------------------------------

    is_url = (
        source.startswith("http://")
        or source.startswith("https://")
    )

    # --------------------------------------------------------
    # YOUTUBE URL
    # --------------------------------------------------------

    if is_url:

        print()
        print("Detected YouTube URL.")
        print()

        # Download YouTube audio
        wav_path = download_youtube_audio(
            source
        )

    # --------------------------------------------------------
    # LOCAL FILE
    # --------------------------------------------------------

    else:

        print()
        print("Detected local file.")
        print()

        # Convert local file to WAV
        wav_path = convert_to_wav(
            source
        )

    # --------------------------------------------------------
    # CHUNK AUDIO
    # --------------------------------------------------------

    print(
        "Chunking audio..."
    )

    chunks = chunk_audio(
        wav_path,
        chunk_minutes=10
    )

    print()
    print(
        f"Audio ready — "
        f"{len(chunks)} chunk(s) created."
    )
    print()

    return chunks