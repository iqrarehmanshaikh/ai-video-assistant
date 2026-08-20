from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
import os


# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv()


# =========================================================
# MISTRAL LLM
# =========================================================

def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )


# =========================================================
# SPLIT TRANSCRIPT
# =========================================================

def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200,
    )

    return splitter.split_text(transcript)


# =========================================================
# SUMMARIZE TRANSCRIPT
# =========================================================

def summarize(transcript: str) -> str:

    llm = get_llm()

    # ---------------------------------------------------------
    # SUMMARIZE EACH CHUNK
    # ---------------------------------------------------------

    map_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Summarize this portion of a meeting transcript concisely.",
            ),
            (
                "human",
                "{text}",
            ),
        ]
    )

    map_chain = (
        map_prompt
        | llm
        | StrOutputParser()
    )

    chunks = split_transcript(transcript)

    chunk_summaries = []

    for chunk in chunks:
        summary = map_chain.invoke(
            {"text": chunk}
        )

        chunk_summaries.append(summary)

    # ---------------------------------------------------------
    # COMBINE ALL CHUNK SUMMARIES
    # ---------------------------------------------------------

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert meeting summarizer. "
                "Combine these partial summaries into one final "
                "professional meeting summary in bullet points.",
            ),
            (
                "human",
                "{text}",
            ),
        ]
    )

    combined_chain = (
        RunnablePassthrough()
        | RunnableLambda(
            lambda x: {"text": x}
        )
        | combined_prompt
        | llm
        | StrOutputParser()
    )

    return combined_chain.invoke(combined)


# =========================================================
# GENERATE MEETING TITLE
# =========================================================

def generate_title(transcript: str) -> str:

    llm = get_llm()

    title_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Based on the meeting transcript, generate "
                "a short professional meeting title "
                "(max 8 words). "
                "Only return the title, nothing else.",
            ),
            (
                "human",
                "{text}",
            ),
        ]
    )

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(
            lambda x: {"text": x}
        )
        | title_prompt
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(
        transcript[:2000]
    )