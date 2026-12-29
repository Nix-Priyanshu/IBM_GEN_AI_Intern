# 📚 AI-Powered Study Buddy

A single-file Streamlit web application powered by Google's Gemini API (`gemini-2.0-flash`) designed to act as a personal AI tutor. Students can break down complex concepts, summarize study notes or PDFs, generate interactive multiple-choice quizzes, practice with flip-style flashcards, and ask follow-up questions in a conversational chat interface.

<img width="1354" height="627" alt="image" src="https://github.com/user-attachments/assets/1cf93ea1-da8d-4c8c-9638-2cf4470f25ac" />

<img width="1365" height="672" alt="img" src="https://github.com/user-attachments/assets/5e8f84c1-500a-4b4c-adad-8d984df46dd0" />


---

## ✨ Features

- **🧠 Explain a Concept:** Get tailored explanations (`Beginner`, `Intermediate`, or `Advanced`) complete with a simple overview, detailed breakdown, real-world example, key takeaways, and an easy-to-grasp analogy.
- **📝 Summarize Notes:** Paste raw study notes or upload `.txt` / `.pdf` files to extract a concise summary, key bullet points, core concepts, and important definitions.
- **❓ Generate Quiz:** Auto-generate customizable MCQ quizzes (5, 10, or 15 questions across `Easy`, `Medium`, or `Hard` difficulty) from any topic or pasted notes, complete with instant grading and answer explanations.
- **🃏 Flashcards:** Create interactive, flip-style flashcard decks (4–20 cards) from topics or notes for quick revision.
- **💬 Ask Study Buddy:** Chat with an AI tutor with conversation context memory to clear up academic doubts in real time.
- **🔑 Flexible API Key Management:** Load your Gemini API key automatically from a `.env` file or enter it directly in the app sidebar for session-only use.

---

## 🛠️ Tech Stack

- **Frontend & App Framework:** Streamlit (`>=1.38.0`)
- **AI Model & SDK:** Google Generative AI (`google-generativeai>=0.8.0`) using `gemini-2.0-flash`
- **PDF Parsing:** `pypdf` (`>=4.3.0`)
- **Environment Management:** `python-dotenv` (`>=1.0.1`)

---

## 📂 Project Structure

```text
ai-study-buddy/
├── app.py              # Main single-file Streamlit application
├── requirements.txt    # Python dependencies
├── .env.example        # Template for environment variables
└── README.md           # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites

- Python **3.9** or higher
- A Google Gemini API key from Google AI Studio

### 2. Clone the Repository

```bash
git clone <your-repository-url>
cd ai-study-buddy
```

### 3. Create a Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Your API Key

You have two options to provide your Gemini API key:

**Option A: Using a `.env` file (Recommended for local use)**
1. Create a `.env` file in the root directory (or copy `.env.example`):
   ```bash
   cp .env.example .env
   ```
2. Add your API key to `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

**Option B: Via the App Sidebar**
- Skip the `.env` file and paste your key directly into the **🔑 Gemini API Key** section in the sidebar once the app launches. *(Note: Sidebar keys take priority over `.env` and are stored only in session memory).*

### 6. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your default browser at `http://localhost:8501`.

---

## 💡 Usage Tips

- **File Uploads:** When summarizing PDFs, ensure the file contains selectable text—scanned or image-only PDFs cannot be extracted by `pypdf`.
- **Input Limits:** Note summarization, quiz generation, and flashcard creation process up to the first **15,000 characters** of input text to stay well within prompt limits.
- **Chat Context:** The **Ask Study Buddy** chat remembers the last **10 messages** in your current session for follow-up questions.
