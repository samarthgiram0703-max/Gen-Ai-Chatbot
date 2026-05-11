# 🏠 Chat with Customer Data — Pune Real Estate AI Chatbot

A RAG (Retrieval-Augmented Generation) powered chatbot that lets you query your Pune real estate customer Excel data using plain English. Built with Streamlit + Sentence Transformers + FAISS + Google Gemini API.

---

## 📁 Project Structure

```
chatwithcustomer/
│
├── venv/                                      # Python virtual environment
├── app.py                                     # Streamlit frontend
├── rag_engine.py                              # RAG pipeline (FAISS + Gemini)
├── pune_real_estate_leads_updated.xlsx        # Your Excel data file
├── requirements.txt                           # Python dependencies
└── .env                                       # API key (you create this)
```

---

## ⚙️ Setup — Step by Step

### Step 1 — Clone or Download the Project

Download and extract the project folder, or clone it:

```bash
git clone <your-repo-url>
cd chatwithcustomer
```

---

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv
```

---

### Step 3 — Activate the Virtual Environment

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

✅ You should see `(venv)` at the start of your terminal line.

---

### Step 4 — Install Dependencies

```bash
venv\Scripts\python.exe -m pip install streamlit pandas numpy openpyxl requests python-dotenv sentence-transformers faiss-cpu torch torchvision
```

> ⚠️ Always use `venv\Scripts\python.exe -m pip install` to ensure packages go into the venv and not your global Python.

---

### Step 5 — Get a Gemini API Key

1. Go to https://aistudio.google.com/app/apikey
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key

---

### Step 6 — Create a `.env` File

In your project root folder (`chatwithcustomer/`), create a file named `.env`:

```
GEMINI_API_KEY=your_api_key_here
```

> Replace `your_api_key_here` with the key you copied in Step 5.
> Do NOT add quotes around the key.

---

### Step 7 — Add Your Excel File

Place your Excel file in the project root folder and name it:

```
pune_real_estate_leads_updated.xlsx
```

Or you can upload any Excel file directly from the sidebar in the app.

---

### Step 8 — Run the App

```bash
venv\Scripts\python.exe -m streamlit run app.py
```

The app will open automatically in your browser at:

```
http://localhost:8501
```

---

## 💬 How to Use

1. Open the app in your browser
2. Your Excel data loads automatically from the sidebar
3. Type any question in the chat box at the bottom, for example:
   - "How many customers have budget above 90 lakhs?"
   - "List customers looking for 2BHK"
   - "Which location has the most leads?"
   - "Show customers expecting possession in 2026"
4. Click any Sample Question from the sidebar for quick queries
5. The AI will analyze your data and reply instantly


## 🛠️ Tech Stack

| Component          | Library                        |
|--------------------|--------------------------------|
| Frontend UI        | Streamlit                      |
| Data Analysis      | Pandas, NumPy                  |
| Semantic Search    | Sentence Transformers, FAISS   |
| AI / LLM           | Google Gemini API              |
| Excel Reading      | OpenPyXL                       |
| Environment Vars   | python-dotenv                  |

---

## 📌 Notes

- The app works offline for data analysis — Gemini is only called to format the final answer in plain English.
- If Gemini is unavailable, the raw Pandas analysis still runs correctly.
- All customer data stays local on your machine — only the text prompt is sent to Gemini.

---

## 👨‍💻 Author

Built by Samarth — Pune Real Estate AI Assistant Project
