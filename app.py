import os
import tempfile
import streamlit as st
from backend.audio_extractor import AudioExtractor
from backend.transcriber import VoskTranscriber
from backend.summarizer import TransformersSummarizer, SumySummarizer, CustomSummarizer
from googletrans import Translator
from transformers import pipeline

st.set_page_config(page_title="Video to Text Converter", layout="wide")

@st.cache_resource
def load_transcriber(transcriber_type="vosk"):
    return VoskTranscriber()

@st.cache_resource
def load_summarizer(summarizer_type="transformers"):
    if summarizer_type == "transformers":
        return TransformersSummarizer()
    elif summarizer_type == "sumy":
        return SumySummarizer()
    elif summarizer_type == "custom":
        return CustomSummarizer()
    return TransformersSummarizer()

def download_vosk_model():
    model_dir = "models"
    model_path = os.path.join(model_dir, "vosk-model-small-en-us-0.15")
    if not os.path.exists(model_path):
        os.makedirs(model_dir, exist_ok=True)
        with st.spinner("Downloading Vosk speech recognition model..."):
            import urllib.request, zipfile
            url = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
            zip_path = os.path.join(model_dir, "vosk-model.zip")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(model_dir)
            os.remove(zip_path)
        st.success("Model downloaded successfully!")
    return model_path

def process_video(video_path, transcriber_type, summarizer_type, progress_bar):
    results = {"status": "processing", "audio_path": None, "transcription": None, "summary": None}
    try:
        audio_extractor = AudioExtractor()
        audio_path = audio_extractor.extract_audio(video_path)
        results["audio_path"] = audio_path
        progress_bar.progress(20)

        transcriber = load_transcriber(transcriber_type)
        transcription = transcriber.transcribe(audio_path)
        results["transcription"] = transcription
        progress_bar.progress(60)

        summarizer = load_summarizer(summarizer_type)
        summary = summarizer.summarize(transcription)
        results["summary"] = summary
        progress_bar.progress(100)

        results["status"] = "completed"
    except Exception as e:
        results["error"] = str(e)
        results["status"] = "error"
    return results

def translate_text(text, target_lang):
    translator = Translator()
    try:
        translated = translator.translate(text, dest=target_lang)
        return translated.text
    except Exception as e:
        return f"[Translation error: {str(e)}]"

def generate_qa_from_summary(summary):
    # Using a pre-trained Hugging Face model for Question-Answer generation
    qa_pipeline = pipeline("question-answering")
    questions = [
        "What is the main topic of the summary?"  # Reduced to one main question
    ]
    answers = []
    
    for question in questions:
        result = qa_pipeline(question=question, context=summary)
        answers.append({"question": question, "answer": result['answer']})
    
    return answers

def main():
    st.title("🎥 Video to Text Converter with Multilingual Output and QA Generator")
    model_path = download_vosk_model()

    st.sidebar.header("Settings")
    transcriber_type = "vosk"
    summarizer_type = st.sidebar.radio("Select Summarization Method:", ["transformers", "sumy", "custom"], index=0)

    st.header("Upload a Video File")
    uploaded_file = st.file_uploader("Choose a video", type=["mp4", "avi", "mov", "mkv"])

    if 'transcription' not in st.session_state:
        st.session_state.transcription = None
        st.session_state.summary = None
        st.session_state.qa = None

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            video_path = tmp_file.name
        st.video(video_path)

        if st.button("🔍 Process Video"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            status_text.text("Processing started...")

            results = process_video(video_path, transcriber_type, summarizer_type, progress_bar)

            if results["status"] == "completed":
                st.session_state.transcription = results["transcription"]
                st.session_state.summary = results["summary"]
                status_text.text("✅ Processing Completed")
            elif results["status"] == "error":
                st.error(f"Error: {results['error']}")
                status_text.text("❌ Processing failed.")

            try:
                os.remove(video_path)
                if results["audio_path"]:
                    os.remove(results["audio_path"])
            except:
                pass

    if st.session_state.transcription and st.session_state.summary:
        st.header("📝 Transcription")
        st.text_area("Full Transcription", st.session_state.transcription, height=200)

        st.header("🧠 Summary")
        st.text_area("Summary", st.session_state.summary, height=150)

        st.download_button("Download Transcription", st.session_state.transcription, "transcription.txt", "text/plain")
        st.download_button("Download Summary", st.session_state.summary, "summary.txt", "text/plain")

        # QA Section
        if st.checkbox("Generate Questions and Answers from Summary", value=False):
            st.header("❓ Question-Answer Generator")
            qa_data = generate_qa_from_summary(st.session_state.summary)
            
            for qa in qa_data:
                st.markdown(f"**Q:** {qa['question']}")
                st.markdown(f"**A:** {qa['answer']}")

        with st.expander("🌍 Translate Summary"):
            lang_options = {
                "Spanish": "es",
                "French": "fr",
                "German": "de",
                "Hindi": "hi",
                "Japanese": "ja",
                "Malayalam": "ml",
                "Chinese (Simplified)": "zh-cn"
            }
            selected_langs = st.multiselect("Select Languages", list(lang_options.keys()), key="translate_langs")
            for lang in selected_langs:
                translated = translate_text(st.session_state.summary, lang_options[lang])
                st.subheader(f"{lang} Translation")
                st.text_area(f"{lang}:", translated, height=150)

    with st.expander("📌 How to Use"):
        st.markdown("""
        1. Upload a video file (e.g. `.mp4`, `.avi`)
        2. Select summarization method
        3. Click **Process Video**
        4. View or download transcription and summary
        5. Translate output to multiple languages (non-refresh)
        6. (Optional) Generate questions and answers from the summary
        """)

if __name__ == "__main__":
    main()
