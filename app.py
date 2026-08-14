"""
AI-Powered Study Buddy
-----------------------
A single-file Streamlit application that uses Google's Gemini API to help
students explain concepts, summarize notes, generate quizzes, generate
flashcards, and answer academic doubts in a chat interface.

Run with:
    streamlit run app.py

Requires a GEMINI_API_KEY set in a .env file (see .env.example).
"""

import io
import json
import os
import re

import streamlit as st
from dotenv import load_dotenv

try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


# =========================================================================
# CONFIG & SETUP
# =========================================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = "gemini-2.0-flash"

st.set_page_config(
    page_title="AI Study Buddy",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================================
# AI HELPER FUNCTIONS
# =========================================================================

def get_active_api_key() -> str:
    """
    Return the API key to use: a manually entered key in the sidebar takes
    priority over the one loaded from the .env file.
    """
    manual_key = st.session_state.get("manual_api_key", "").strip()
    return manual_key if manual_key else API_KEY


@st.cache_resource(show_spinner=False)
def _build_model(api_key: str):
    """Create and cache a Gemini model client for a given key. Returns None if unavailable."""
    if genai is None or not api_key:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(MODEL_NAME)


def _get_model():
    """Fetch (or build) the model client for the currently active API key."""
    return _build_model(get_active_api_key())


def ai_ready():
    """Check whether the Gemini client is configured and ready to use."""
    return genai is not None and bool(get_active_api_key())


def call_gemini(prompt: str, temperature: float = 0.7):
    """
    Send a prompt to Gemini and return (text, error).
    Exactly one of the two return values will be non-None/non-empty.
    """
    if not ai_ready():
        return None, (
            "Gemini API is not configured. Enter your API key in the sidebar, "
            "or add GEMINI_API_KEY to a .env file (see .env.example) and restart the app."
        )

    model = _get_model()
    try:
        response = model.generate_content(
            prompt,
            generation_config={"temperature": temperature, "max_output_tokens": 4096},
        )
        text = (response.text or "").strip()
        if not text:
            return None, "The AI returned an empty response. Please try again."
        return text, None
    except Exception as e:  # noqa: BLE001 - surface any API error to the user
        return None, f"Error calling Gemini API: {e}"


def extract_json(text: str):
    """
    Best-effort extraction of a JSON object from an LLM text response.
    Strips markdown code fences and grabs the outermost {...} block.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    cleaned = cleaned.strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        # Try array form as a fallback
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end < start:
            raise ValueError("No JSON object found in AI response.")
    cleaned = cleaned[start:end + 1]
    return json.loads(cleaned)


def read_uploaded_file(uploaded_file):
    """Read text content from an uploaded TXT or PDF file. Returns (text, error)."""
    if uploaded_file is None:
        return "", None

    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        try:
            return uploaded_file.read().decode("utf-8", errors="ignore"), None
        except Exception as e:  # noqa: BLE001
            return "", f"Could not read TXT file: {e}"

    if name.endswith(".pdf"):
        if PdfReader is None:
            return "", "PDF support requires the 'pypdf' package. Install it with: pip install pypdf"
        try:
            reader = PdfReader(io.BytesIO(uploaded_file.read()))
            text = ""
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
            if not text.strip():
                return "", "Could not extract any text from this PDF (it may be scanned/image-based)."
            return text, None
        except Exception as e:  # noqa: BLE001
            return "", f"Could not read PDF file: {e}"

    return "", "Unsupported file type. Please upload a .txt or .pdf file."


# =========================================================================
# PROMPT TEMPLATES (one per feature, structured for reliable parsing)
# =========================================================================

def prompt_explain_concept(topic: str, level: str) -> str:
    return f"""You are an expert, friendly tutor helping a student understand a concept.

Topic/question: "{topic}"
Target difficulty level: {level}

Respond with ONLY a valid JSON object (no markdown fences, no extra text) in
exactly this shape:
{{
  "simple_explanation": "a short, plain-language explanation (2-4 sentences)",
  "detailed_explanation": "a more thorough explanation appropriate for the {level} level",
  "real_world_example": "one concrete real-world example illustrating the concept",
  "key_points": ["key point 1", "key point 2", "key point 3"],
  "analogy": "a simple analogy that makes the concept easier to grasp"
}}

Rules:
- Adapt vocabulary and depth to the {level} level.
- Keep language clear and avoid unnecessary jargon.
- key_points should have 3 to 6 short items.
- Return ONLY the JSON object, nothing else."""


def prompt_summarize_notes(notes: str) -> str:
    return f"""You are an expert study assistant. Summarize the following study notes
for a student who wants to revise quickly.

NOTES:
\"\"\"{notes}\"\"\"

Respond with ONLY a valid JSON object (no markdown fences, no extra text) in
exactly this shape:
{{
  "short_summary": "a concise 2-4 sentence summary of the notes",
  "bullet_points": ["important point 1", "important point 2", "..."],
  "key_concepts": ["concept 1", "concept 2", "..."],
  "important_definitions": [
    {{"term": "term name", "definition": "clear short definition"}}
  ]
}}

Rules:
- bullet_points should have 4 to 10 items.
- Only include definitions for terms that actually appear in the notes.
- Return ONLY the JSON object, nothing else."""


def prompt_generate_quiz(source_type: str, source_content: str, num_questions: int, difficulty: str) -> str:
    return f"""You are an expert quiz creator for students. Create a multiple-choice quiz.

Source type: {source_type}
Source content:
\"\"\"{source_content}\"\"\"

Requirements:
- Generate exactly {num_questions} questions.
- Difficulty level: {difficulty}
- Each question must have exactly 4 options.
- Exactly one option must be correct, and it must match one of the option strings exactly.
- Include a short explanation for why the correct answer is correct.

Respond with ONLY a valid JSON object (no markdown fences, no extra text) in
exactly this shape:
{{
  "questions": [
    {{
      "question": "question text",
      "options": ["option A", "option B", "option C", "option D"],
      "correct_answer": "the exact text of the correct option",
      "explanation": "brief explanation of the correct answer"
    }}
  ]
}}

Return ONLY the JSON object, nothing else."""


def prompt_generate_flashcards(source_type: str, source_content: str, num_cards: int) -> str:
    return f"""You are an expert study assistant. Create flashcards for quick revision.

Source type: {source_type}
Source content:
\"\"\"{source_content}\"\"\"

Requirements:
- Generate exactly {num_cards} flashcards.
- "front" should be a short question, term, or concept.
- "back" should be a concise, clear answer or explanation.

Respond with ONLY a valid JSON object (no markdown fences, no extra text) in
exactly this shape:
{{
  "flashcards": [
    {{"front": "question or term", "back": "answer or explanation"}}
  ]
}}

Return ONLY the JSON object, nothing else."""


def prompt_doubt_chat(history: list, question: str) -> str:
    history_text = ""
    for msg in history[-10:]:  # keep a reasonable context window
        role = "Student" if msg["role"] == "user" else "Study Buddy"
        history_text += f"{role}: {msg['content']}\n"

    return f"""You are "Study Buddy", a friendly and patient AI tutor chatting with a student.
Give clear, correct answers. Avoid unnecessarily complex language. Use short
examples where they help understanding. Keep replies focused and not overly long.

Conversation so far:
{history_text}

Student: {question}

Respond as Study Buddy, in plain text (not JSON), continuing the conversation naturally."""


# =========================================================================
# SESSION STATE INITIALIZATION
# =========================================================================

def init_state():
    defaults = {
        "page": "Home",
        "manual_api_key": "",
        "chat_history": [],
        "quiz_data": None,
        "quiz_answers": {},
        "quiz_submitted": False,
        "flashcards": None,
        "flashcard_index": 0,
        "flashcard_flipped": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# =========================================================================
# UI HELPERS
# =========================================================================

def api_key_banner():
    if not ai_ready():
        st.warning(
            "⚠️ **Gemini API key not found.** Enter your key in the sidebar, "
            "or add `GEMINI_API_KEY=your_key_here` to a `.env` file in the "
            "project folder and restart the app.",
            icon="⚠️",
        )


def page_header(title: str, subtitle: str, icon: str):
    st.markdown(f"## {icon} {title}")
    st.caption(subtitle)
    st.divider()


# =========================================================================
# PAGE: HOME / DASHBOARD
# =========================================================================

def render_home():
    st.markdown("# 📚 AI-Powered Study Buddy")
    st.markdown(
        "##### Your personal AI tutor — explain concepts, summarize notes, "
        "generate quizzes and flashcards, and get your doubts solved instantly."
    )
    api_key_banner()
    st.write("")

    features = [
        ("🧠", "Explain a Concept", "Get simple, detailed, and example-driven explanations at your level.", "Explain a Concept"),
        ("📝", "Summarize Notes", "Turn long notes into short summaries, bullet points, and key definitions.", "Summarize Notes"),
        ("❓", "Generate Quiz", "Auto-create MCQ quizzes from any topic or your own notes.", "Generate Quiz"),
        ("🃏", "Flashcards", "Generate flip-style flashcards for quick revision.", "Flashcards"),
        ("💬", "Ask Study Buddy", "Chat with an AI tutor about anything you're stuck on.", "Ask Study Buddy"),
    ]

    cols = st.columns(3)
    for i, (icon, title, desc, target) in enumerate(features):
        with cols[i % 3]:
            with st.container(border=True):
                st.markdown(f"### {icon} {title}")
                st.write(desc)
                if st.button(f"Open {title}", key=f"home_{target}", use_container_width=True):
                    st.session_state.page = target
                    st.rerun()

    st.write("")
    st.info(
        "💡 **Tip:** Use the sidebar to navigate between features at any time.",
        icon="💡",
    )


# =========================================================================
# PAGE: EXPLAIN A CONCEPT
# =========================================================================

def render_explain_concept():
    page_header("Explain a Concept", "Ask about any topic and get an explanation tailored to your level.", "🧠")
    api_key_banner()

    topic = st.text_input("Enter a topic or question", placeholder="e.g. What is Machine Learning?")
    level = st.selectbox("Difficulty level", ["Beginner", "Intermediate", "Advanced"])

    if st.button("Explain", type="primary", disabled=not ai_ready()):
        if not topic.strip():
            st.warning("Please enter a topic or question first.")
        else:
            with st.spinner("Thinking through the best explanation..."):
                text, err = call_gemini(prompt_explain_concept(topic.strip(), level))
            if err:
                st.error(err)
            else:
                try:
                    data = extract_json(text)
                except (ValueError, json.JSONDecodeError):
                    st.error("Could not parse the AI's response. Please try again.")
                    st.text_area("Raw AI response", text, height=200)
                else:
                    st.success(f"Here's your **{level}**-level explanation of *{topic}*:")

                    st.markdown("#### 🔹 Simple Explanation")
                    st.write(data.get("simple_explanation", "—"))

                    st.markdown("#### 🔹 Detailed Explanation")
                    st.write(data.get("detailed_explanation", "—"))

                    st.markdown("#### 🔹 Real-World Example")
                    st.write(data.get("real_world_example", "—"))

                    st.markdown("#### 🔹 Key Points")
                    for point in data.get("key_points", []):
                        st.markdown(f"- {point}")

                    if data.get("analogy"):
                        st.markdown("#### 🔹 Analogy")
                        st.info(data["analogy"])


# =========================================================================
# PAGE: SUMMARIZE NOTES
# =========================================================================

def render_summarize_notes():
    page_header("Summarize Notes", "Paste your notes or upload a file to get a quick summary.", "📝")
    api_key_banner()

    notes_text = st.text_area("Paste your study notes here", height=200, placeholder="Paste long notes...")
    uploaded_file = st.file_uploader("...or upload a TXT / PDF file (optional)", type=["txt", "pdf"])

    if st.button("Summarize", type="primary", disabled=not ai_ready()):
        combined_notes = notes_text.strip()

        if uploaded_file is not None:
            file_text, file_err = read_uploaded_file(uploaded_file)
            if file_err:
                st.error(file_err)
                return
            combined_notes = (combined_notes + "\n\n" + file_text).strip()

        if not combined_notes:
            st.warning("Please paste some notes or upload a file first.")
        else:
            with st.spinner("Reading and summarizing your notes..."):
                text, err = call_gemini(prompt_summarize_notes(combined_notes[:15000]))
            if err:
                st.error(err)
            else:
                try:
                    data = extract_json(text)
                except (ValueError, json.JSONDecodeError):
                    st.error("Could not parse the AI's response. Please try again.")
                    st.text_area("Raw AI response", text, height=200)
                else:
                    st.markdown("#### 🔹 Short Summary")
                    st.write(data.get("short_summary", "—"))

                    st.markdown("#### 🔹 Important Bullet Points")
                    for point in data.get("bullet_points", []):
                        st.markdown(f"- {point}")

                    st.markdown("#### 🔹 Key Concepts")
                    concepts = data.get("key_concepts", [])
                    if concepts:
                        st.write(", ".join(concepts))

                    definitions = data.get("important_definitions", [])
                    if definitions:
                        st.markdown("#### 🔹 Important Definitions")
                        for d in definitions:
                            st.markdown(f"**{d.get('term', '')}:** {d.get('definition', '')}")


# =========================================================================
# PAGE: QUIZ GENERATOR
# =========================================================================

def render_quiz():
    page_header("Generate Quiz", "Create a multiple-choice quiz from a topic or your notes.", "❓")
    api_key_banner()

    source_choice = st.radio("Generate quiz from:", ["Topic", "Notes/Text"], horizontal=True)
    if source_choice == "Topic":
        source_content = st.text_input("Enter a topic", placeholder="e.g. Photosynthesis")
    else:
        source_content = st.text_area("Paste your notes/text", height=180)

    col1, col2 = st.columns(2)
    with col1:
        num_questions = st.selectbox("Number of questions", [5, 10, 15])
    with col2:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])

    if st.button("Generate Quiz", type="primary", disabled=not ai_ready()):
        if not source_content.strip():
            st.warning("Please enter a topic or paste some notes first.")
        else:
            with st.spinner("Building your quiz..."):
                text, err = call_gemini(
                    prompt_generate_quiz(source_choice, source_content.strip()[:15000], num_questions, difficulty),
                    temperature=0.8,
                )
            if err:
                st.error(err)
            else:
                try:
                    data = extract_json(text)
                    questions = data.get("questions", [])
                    if not questions:
                        raise ValueError("No questions returned.")
                except (ValueError, json.JSONDecodeError):
                    st.error("Could not parse the quiz from the AI's response. Please try again.")
                    st.text_area("Raw AI response", text, height=200)
                else:
                    st.session_state.quiz_data = questions
                    st.session_state.quiz_answers = {}
                    st.session_state.quiz_submitted = False
                    st.success(f"Quiz generated with {len(questions)} questions!")

    st.divider()

    quiz = st.session_state.quiz_data
    if quiz:
        st.markdown("### 📋 Your Quiz")
        with st.form("quiz_form"):
            for i, q in enumerate(quiz):
                st.markdown(f"**Q{i + 1}. {q.get('question', '')}**")
                options = q.get("options", [])
                key = f"quiz_q_{i}"
                default_index = None
                selected = st.radio(
                    "Select an answer:",
                    options,
                    index=default_index,
                    key=key,
                    label_visibility="collapsed",
                )
                st.session_state.quiz_answers[i] = selected
                st.write("")

            submitted = st.form_submit_button("Submit Quiz", type="primary")
            if submitted:
                st.session_state.quiz_submitted = True

        if st.session_state.quiz_submitted:
            score = 0
            st.markdown("### ✅ Results")
            for i, q in enumerate(quiz):
                user_answer = st.session_state.quiz_answers.get(i)
                correct_answer = q.get("correct_answer")
                is_correct = user_answer == correct_answer
                if is_correct:
                    score += 1

                with st.container(border=True):
                    icon = "✅" if is_correct else "❌"
                    st.markdown(f"{icon} **Q{i + 1}. {q.get('question', '')}**")
                    st.write(f"Your answer: {user_answer if user_answer else '_(no answer selected)_'}")
                    if not is_correct:
                        st.write(f"Correct answer: **{correct_answer}**")
                    st.caption(f"Explanation: {q.get('explanation', '—')}")

            st.markdown(f"## 🏆 Final Score: {score} / {len(quiz)}")

            if st.button("Start a New Quiz"):
                st.session_state.quiz_data = None
                st.session_state.quiz_answers = {}
                st.session_state.quiz_submitted = False
                st.rerun()


# =========================================================================
# PAGE: FLASHCARDS
# =========================================================================

def render_flashcards():
    page_header("Flashcards", "Generate flip-style flashcards for quick revision.", "🃏")
    api_key_banner()

    source_choice = st.radio("Generate flashcards from:", ["Topic", "Notes/Text"], horizontal=True)
    if source_choice == "Topic":
        source_content = st.text_input("Enter a topic", placeholder="e.g. Cell Biology")
    else:
        source_content = st.text_area("Paste your notes/text", height=180)

    num_cards = st.slider("Number of flashcards", min_value=4, max_value=20, value=8)

    if st.button("Generate Flashcards", type="primary", disabled=not ai_ready()):
        if not source_content.strip():
            st.warning("Please enter a topic or paste some notes first.")
        else:
            with st.spinner("Creating your flashcards..."):
                text, err = call_gemini(
                    prompt_generate_flashcards(source_choice, source_content.strip()[:15000], num_cards)
                )
            if err:
                st.error(err)
            else:
                try:
                    data = extract_json(text)
                    cards = data.get("flashcards", [])
                    if not cards:
                        raise ValueError("No flashcards returned.")
                except (ValueError, json.JSONDecodeError):
                    st.error("Could not parse flashcards from the AI's response. Please try again.")
                    st.text_area("Raw AI response", text, height=200)
                else:
                    st.session_state.flashcards = cards
                    st.session_state.flashcard_index = 0
                    st.session_state.flashcard_flipped = False
                    st.success(f"Generated {len(cards)} flashcards!")

    st.divider()

    cards = st.session_state.flashcards
    if cards:
        idx = st.session_state.flashcard_index
        total = len(cards)
        card = cards[idx]

        st.markdown(f"**Card {idx + 1} of {total}**")

        with st.container(border=True):
            if not st.session_state.flashcard_flipped:
                st.markdown(f"### ❓ {card.get('front', '')}")
                st.caption("Click 'Flip Card' to reveal the answer.")
            else:
                st.markdown(f"### 💡 {card.get('back', '')}")
                st.caption("Click 'Flip Card' to go back to the question.")

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            if st.button("⬅️ Previous", disabled=idx == 0, use_container_width=True):
                st.session_state.flashcard_index -= 1
                st.session_state.flashcard_flipped = False
                st.rerun()
        with col2:
            if st.button("🔄 Flip Card", use_container_width=True):
                st.session_state.flashcard_flipped = not st.session_state.flashcard_flipped
                st.rerun()
        with col3:
            if st.button("Next ➡️", disabled=idx == total - 1, use_container_width=True):
                st.session_state.flashcard_index += 1
                st.session_state.flashcard_flipped = False
                st.rerun()
        with col4:
            if st.button("🔁 Restart Deck", use_container_width=True):
                st.session_state.flashcard_index = 0
                st.session_state.flashcard_flipped = False
                st.rerun()


# =========================================================================
# PAGE: DOUBT SOLVER CHAT
# =========================================================================

def render_chat():
    page_header("Ask Study Buddy", "Chat with your AI tutor about anything you're stuck on.", "💬")
    api_key_banner()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("Ask a question...", disabled=not ai_ready())

    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                text, err = call_gemini(prompt_doubt_chat(st.session_state.chat_history, question))
            if err:
                st.error(err)
            else:
                st.write(text)
                st.session_state.chat_history.append({"role": "assistant", "content": text})

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()


# =========================================================================
# NAVIGATION / MAIN
# =========================================================================

PAGES = {
    "Home": render_home,
    "Explain a Concept": render_explain_concept,
    "Summarize Notes": render_summarize_notes,
    "Generate Quiz": render_quiz,
    "Flashcards": render_flashcards,
    "Ask Study Buddy": render_chat,
}


def render_sidebar():
    st.sidebar.markdown("# 📚 Study Buddy")
    st.sidebar.caption("Your AI-powered learning companion")
    st.sidebar.divider()

    choice = st.sidebar.radio(
        "Navigate",
        list(PAGES.keys()),
        index=list(PAGES.keys()).index(st.session_state.page),
        label_visibility="collapsed",
    )
    st.session_state.page = choice

    st.sidebar.divider()
    with st.sidebar.expander("🔑 Gemini API Key", expanded=not ai_ready()):
        entered_key = st.text_input(
            "Enter your Gemini API key",
            value=st.session_state.manual_api_key,
            type="password",
            placeholder="AIza...",
            help="Get a free key at https://aistudio.google.com/app/apikey. "
                 "Stored only for this session — never written to disk.",
        )
        if entered_key != st.session_state.manual_api_key:
            st.session_state.manual_api_key = entered_key
            st.rerun()

        if st.session_state.manual_api_key and st.button("Clear key", use_container_width=True):
            st.session_state.manual_api_key = ""
            st.rerun()

    status = "🟢 Connected" if ai_ready() else "🔴 Not configured"
    source = ""
    if ai_ready():
        source = " (manual)" if st.session_state.manual_api_key.strip() else " (.env)"
    st.sidebar.caption(f"Gemini API status: {status}{source}")


def main():
    render_sidebar()
    PAGES[st.session_state.page]()


if __name__ == "__main__":
    main()
