import re

import streamlit as st
from groq import RateLimitError

from agent.pipeline import answer_question
from config import settings
from ingestion.process_video import process_video
from memory.conversation import clear_history, load_history, save_history

st.set_page_config(page_title="YouTube AI Chatbot", page_icon="🎬", layout="wide")


def video_link(video_id, seconds):
    return f"https://www.youtube.com/watch?v={video_id}&t={int(seconds)}s"


def link_citations(answer, sources, video_id):
    def replace(match):
        number = int(match.group(1))
        if not 1 <= number <= len(sources):
            return match.group(0)
        return f"[\\[{number}\\]]({video_link(video_id, sources[number - 1]['start'])})"

    return re.sub(r"\[(\d+)\]", replace, answer)


st.title("🎬 YouTube AI Chatbot")
st.caption("Ask questions about a YouTube video that has English captions.")

missing = settings.missing_keys()
if missing:
    st.error(f"Add these to your .env file and restart: {', '.join(missing)}")
    st.stop()

st.session_state.setdefault("video_id", None)
st.session_state.setdefault("chat_history", [])

with st.sidebar:
    st.header("Settings")
    compress = st.toggle("Contextual compression", value=True)
    verify = st.toggle("Verify answers", value=True, help="Uses one more LLM call.")
    image_file = st.file_uploader(
        "Screenshot (used until you remove it)", type=["png", "jpg", "jpeg"]
    )
    if st.session_state.video_id and st.button("Clear chat memory"):
        clear_history(st.session_state.video_id)
        st.session_state.chat_history = []

url = st.text_input("YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")

if st.button("Process video"):
    try:
        with st.spinner("Reading the transcript and building the index..."):
            video_id, count, domain = process_video(url)
        st.session_state.video_id = video_id
        st.session_state.chat_history = load_history(video_id)
        st.success(f"Ready: {count} parts indexed. Topic: {domain}.")
    except Exception as error:
        st.error(f"Could not process the video: {error}")

video_id = st.session_state.video_id
if not video_id:
    st.stop()

st.video(f"https://www.youtube.com/watch?v={video_id}")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message.get("display", message["content"]))

question = st.chat_input("Ask something about this video...")

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = answer_question(
                    video_id,
                    question,
                    history=st.session_state.chat_history,
                    image=image_file.getvalue() if image_file else None,
                    compress=compress,
                    verify=verify,
                )
        except RateLimitError:
            st.warning("The Groq free-plan limit was reached. Wait and try again.")
        except Exception as error:
            st.error(f"Chat error: {error}")
        else:
            shown = link_citations(result["answer"], result["sources"], video_id)
            if result["image_note"]:
                shown = f"**In your image** (not checked): {result['image_note']}\n\n{shown}"
            st.markdown(shown)

            if result["status"] == "unchecked" and result["sources"]:
                st.caption("⚠️ This answer was not verified.")

            if result["sources"]:
                with st.expander("Sources"):
                    for i, source in enumerate(result["sources"], start=1):
                        link = video_link(video_id, source["start"])
                        st.markdown(f"**[{i}]** [{int(source['start'])}s]({link}): {source['text']}")

            with st.expander("What the agent did"):
                for step in result["steps"]:
                    st.write(step)

            st.session_state.chat_history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": result["answer"], "display": shown},
            ]
            save_history(video_id, st.session_state.chat_history)
