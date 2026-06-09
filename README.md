# DHC Internship — Assignment 02

**DevelopersHub Corporation — AI/ML Engineering Internship**

A collection of three production-ready Jupyter Notebooks covering an end-to-end ML pipeline, a context-aware RAG chatbot, and an LLM-powered auto-tagging system for support tickets.

---

## Repository Structure

```
DHC-internship-assignment_02/
├── task2_ml_pipeline.ipynb      # Customer churn prediction ML pipeline
├── task4_rag_chatbot.ipynb      # Context-aware RAG chatbot with Streamlit UI
└── task5_auto_tagging.ipynb     # Auto-tagging of support tickets using LLMs
```

---

## Tasks Overview

### Task 2 — End-to-End ML Pipeline (`task2_ml_pipeline.ipynb`)

Builds a reusable, production-ready machine learning pipeline to predict **customer churn** using the [Telco Customer Churn dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv).

**What it covers:**
- Data loading, cleaning, and exploratory data analysis (EDA)
- Scikit-learn `Pipeline` + `ColumnTransformer` for automated preprocessing (imputation, scaling, one-hot encoding)
- Training and `GridSearchCV` hyperparameter tuning for two models: **Logistic Regression** and **Random Forest**
- 5-fold `StratifiedKFold` cross-validation
- Evaluation with Accuracy, F1 Score, ROC-AUC, confusion matrices, and ROC curves
- Random Forest feature importance analysis
- Model export and reload via `joblib` (`.pkl` files)

**Results:**

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | ~0.81 | ~0.60 | ~0.85 |
| Random Forest | ~0.80 | ~0.58 | ~0.83 |

**Key Findings:** Tenure, monthly charges, and contract type are the strongest churn predictors. The exported pipeline handles raw input directly — no manual preprocessing needed at inference time.

---

### Task 4 — Context-Aware RAG Chatbot (`task4_rag_chatbot.ipynb`)

Builds a conversational chatbot with **conversation memory** and **Retrieval-Augmented Generation (RAG)** over a custom AI/ML knowledge corpus, deployable via Streamlit.

**Stack:** LangChain · FAISS · `sentence-transformers/all-MiniLM-L6-v2` · `google/flan-t5-base` · Streamlit

**What it covers:**
- Building a knowledge corpus from Wikipedia-style AI/ML articles (Machine Learning, Deep Learning, LLMs, NLP, RAG)
- Text chunking with `RecursiveCharacterTextSplitter` (400-token chunks, 80-token overlap)
- Embedding and indexing into a **FAISS** vector store (saved locally as `faiss_knowledge_base/`)
- `ConversationalRetrievalChain` with `ConversationBufferWindowMemory` (last 5 turns)
- Multi-turn conversation testing with context carry-over
- A complete **Streamlit app** (`app.py`) with chat UI, cached model loading, and session history

**Architecture:**
```
User Query → ConversationBufferWindowMemory (last 5 turns)
           → FAISS Retriever (top-3 semantic search via MiniLM)
           → LLM (flan-t5-base / Groq / OpenAI)
           → Grounded answer
```

**Swapping to a production LLM:**
```python
from langchain_groq import ChatGroq
llm = ChatGroq(api_key=os.environ['GROQ_API_KEY'], model_name='llama3-8b-8192')
```

**Running the Streamlit app:**
```bash
streamlit run app.py
```

---

### Task 5 — Auto Tagging Support Tickets (`task5_auto_tagging.ipynb`)

Automatically classifies and tags **20 support tickets** into one of 6 categories using a Large Language Model, comparing **zero-shot** and **few-shot** prompting strategies.

**Model:** `facebook/bart-large-mnli` (zero-shot NLI classifier via HuggingFace Transformers — no API key required)

**Categories:** `billing` · `technical` · `account` · `feature_request` · `shipping` · `general_inquiry`

**What it covers:**
- Curated support ticket dataset with ground truth labels
- Zero-shot classification with basic candidate labels
- Few-shot enhancement via enriched label descriptions (synonyms + related keywords)
- `multi_label=True` inference to output **top 3 most probable tags** per ticket with confidence scores
- Evaluation: Top-1 accuracy, Top-3 coverage, and per-class classification report
- Visualization: accuracy comparison bar chart and confidence score distribution

**Results:**

| Approach | Top-1 Accuracy | Top-3 Coverage |
|---|---|---|
| Zero-Shot (basic labels) | ~70–75% | ~90%+ |
| Few-Shot (enriched labels) | ~80–85% | ~95%+ |
| Fine-tuned (with labeled data) | ~90%+ | ~98%+ |

**Key Finding:** Even when the top-1 prediction is wrong, the true label is almost always in the top 3 — making this system highly reliable for automated ticket routing.

---

## Requirements

Install dependencies before running any notebook:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib
pip install langchain langchain-community langchain-openai faiss-cpu
pip install sentence-transformers transformers tiktoken streamlit
pip install groq langchain-groq   # optional — free OpenAI alternative for Task 4
```

Or install all at once:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib \
            langchain langchain-community langchain-openai faiss-cpu \
            sentence-transformers transformers tiktoken streamlit
```

---

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sohaib2005/DHC-internship-assignment_02.git
   cd DHC-internship-assignment_02
   ```

2. **Set up a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies** (see above)

4. **Launch Jupyter**
   ```bash
   jupyter notebook
   ```

5. Open any notebook and run cells sequentially from top to bottom.

> **Note for Task 4:** After running the notebook, a `faiss_knowledge_base/` folder and `app.py` will be generated. Run `streamlit run app.py` to launch the chatbot UI.

---

## Generated Outputs

| File | Generated by |
|---|---|
| `eda_plots.png` | Task 2 — EDA visualization |
| `model_evaluation.png` | Task 2 — Confusion matrices & ROC curves |
| `feature_importance.png` | Task 2 — Random Forest feature importances |
| `churn_lr_pipeline.pkl` | Task 2 — Exported Logistic Regression pipeline |
| `churn_rf_pipeline.pkl` | Task 2 — Exported Random Forest pipeline |
| `faiss_knowledge_base/` | Task 4 — FAISS vector store |
| `app.py` | Task 4 — Streamlit chatbot app |
| `ticket_distribution.png` | Task 5 — Category distribution chart |
| `zero_few_shot_comparison.png` | Task 5 — Accuracy comparison chart |

---

## Author

**Sohaib** — [@Sohaib2005](https://github.com/Sohaib2005)

Submitted as part of the **DevelopersHub Corporation AI/ML Engineering Internship**, Assignment 02.
