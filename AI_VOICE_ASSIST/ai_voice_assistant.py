import os

import pyttsx3
import speech_recognition as sr
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Add it to a .env file or export it in your shell.")

# Load AI Model
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.7)
openai_client = OpenAI()

SYSTEM_PROMPT = SystemMessage(
    content="You are a helpful voice assistant. Keep answers short and conversational, "
    "since they will be read aloud. Avoid markdown, lists, and code blocks."
)

# Initialize Memory
chat_history = []

# Initialize Text-to-Speech Engine
engine = pyttsx3.init()
engine.setProperty("rate", 160)  # Adjust speaking speed

# Speech Recognition
recognizer = sr.Recognizer()


# Function to Speak
def speak(text):
    engine.say(text)
    engine.runAndWait()


# Function to Listen
def listen():
    with sr.Microphone() as source:
        print("\n🎤 Listening...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=20)
        except sr.WaitTimeoutError:
            return ""
    try:
        query = recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        print("🤖 Sorry, I couldn't understand. Try again!")
        return ""
    except Exception:
        # Google's free endpoint is blocked on some networks; use OpenAI instead
        try:
            query = openai_client.audio.transcriptions.create(
                model=os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe"),
                file=("speech.wav", audio.get_wav_data(), "audio/wav"),
            ).text.strip()
        except Exception as e:
            print(f"⚠️ Speech Recognition Service Unavailable: {e}")
            return ""
    if not query:
        print("🤖 Sorry, I couldn't understand. Try again!")
        return ""
    print(f"👂 You Said: {query}")
    return query.lower()


# Function to Process AI Responses
def run_chain(question):
    chat_history.append(HumanMessage(content=question))
    response = llm.invoke([SYSTEM_PROMPT, *chat_history]).content
    chat_history.append(AIMessage(content=response))
    return response


# Main Loop
if __name__ == "__main__":
    speak("Hello! I am your AI Assistant. How can I help you today?")
    while True:
        query = listen()
        if "exit" in query or "stop" in query:
            speak("Goodbye! Have a great day.")
            break
        if query:
            try:
                response = run_chain(query)
            except Exception as e:
                chat_history.pop()
                print(f"⚠️ OpenAI error: {e}")
                speak("Sorry, I couldn't reach OpenAI. Please check the terminal for details.")
                continue
            print(f"\n🤖 AI Response: {response}")
            speak(response)
