import os

import pyttsx3
import speech_recognition as sr
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Voice Assistant", page_icon="🤖")
st.title("🤖 AI Voice Assistant")
st.caption("Click Start Listening, ask your question, and hear the answer.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to a .env file or export it in your shell.")
    st.stop()


# Load AI Model
@st.cache_resource
def get_llm():
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.7)


@st.cache_resource
def get_openai_client():
    return OpenAI()


llm = get_llm()

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful voice assistant. Keep answers short and conversational, "
    "since they will be read aloud. Avoid markdown, lists, and code blocks."
)

# Initialize Memory
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Speech Recognition
recognizer = sr.Recognizer()


# Function to Speak AI Responses
def speak(text):
    # pyttsx3 hangs on macOS if one engine is reused across Streamlit reruns
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


# Function to Listen to Voice Input
def listen():
    with sr.Microphone() as source:
        with st.spinner("🎤 Listening... speak now"):
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                audio = recognizer.listen(source, timeout=10, phrase_time_limit=20)
            except sr.WaitTimeoutError:
                st.warning("⌛ No speech detected.")
                return ""
    try:
        query = recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        st.warning("🤖 Sorry, I couldn't understand. Try again!")
        return ""
    except Exception:
        # Google's free endpoint is blocked on some networks; use OpenAI instead
        try:
            query = transcribe_with_openai(audio)
        except Exception as e:
            st.error(f"⚠️ Speech Recognition Service Unavailable: {e}")
            return ""
    if not query:
        st.warning("🤖 Sorry, I couldn't understand. Try again!")
    return query


def transcribe_with_openai(audio):
    return get_openai_client().audio.transcriptions.create(
        model=os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
        file=("speech.wav", audio.get_wav_data(), "audio/wav"),
    ).text.strip()


# Function to Process AI Responses
def run_chain(question):
    history = st.session_state.chat_history
    history.append(HumanMessage(content=question))
    response = llm.invoke([SYSTEM_PROMPT, *history]).content
    history.append(AIMessage(content=response))
    return response


with st.sidebar:
    if st.button("🗑️ Clear History"):
        st.session_state.chat_history.clear()

# Display Chat History
for msg in st.session_state.chat_history:
    role = "user" if msg.type == "human" else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

listen_clicked = st.button("🎤 Start Listening", type="primary")

user_query = listen() if listen_clicked else ""

if user_query:
    with st.chat_message("user"):
        st.write(user_query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                ai_response = run_chain(user_query)
            st.write(ai_response)
            speak(ai_response)
        except Exception as e:
            st.session_state.chat_history.pop()
            st.error(f"OpenAI error: {e}")
