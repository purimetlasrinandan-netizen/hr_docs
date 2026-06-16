# Zyro Dynamics HR Help Desk

A Streamlit-based RAG (Retrieval-Augmented Generation) application that provides instant answers to employee HR questions using company policy documents.

## Features

- 🤖 **AI-Powered Q&A**: Ask questions about HR policies and get instant answers
- 📚 **Document-Based**: Answers sourced from official company policies
- 🔍 **MMR Retrieval**: Advanced retrieval algorithm for accurate context matching
- 🛡️ **Scope Guardrails**: Automatically rejects out-of-scope questions
- 📊 **Source Attribution**: Shows which policy documents were used for answers

## Supported Topics

- Leave policy
- Work from home (WFH)
- Compensation & benefits
- Code of conduct
- POSH (Prevention of Sexual Harassment)
- Onboarding & separation
- Performance reviews
- IT & data security
- Travel & expense reimbursement

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: LLaMA 3.1 8B (via Groq)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **Vector DB**: FAISS
- **Framework**: LangChain

## Setup

### Prerequisites

- Python 3.9+
- Groq API key

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/hr_docs.git
   cd hr_docs
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # On Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file with your API key:
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

### Running the App

```bash
streamlit run app.py
```

The app will be available at `http://localhost:8501`

## Project Structure

```
hr_docs/
├── app.py                              # Main Streamlit application
├── requirements.txt                    # Python dependencies
├── README.md                          # This file
├── .env                               # Environment variables (not in git)
└── *.pdf                              # HR policy documents
```

## Configuration

- **Model**: LLaMA 3.1 8B (customizable in code)
- **Chunk Size**: 800 tokens with 100-token overlap
- **Retrieval**: MMR with top-5 results (20 fetch_k)
- **Temperature**: 0.1 (factual responses)

## Deployment

### Streamlit Cloud

1. Push to GitHub
2. Connect your GitHub repository to Streamlit Cloud
3. Add `GROQ_API_KEY` in Streamlit Cloud secrets
4. Deploy!

## License

Proprietary - Zyro Dynamics Pvt. Ltd.

## Support

For issues or questions, contact: hr@zyro-dynamics.com
