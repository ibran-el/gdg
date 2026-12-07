# Hybrid AI Dyslexia Screening Assistant

A workshop project from **DevFest Arusha 2025** ("AI in Practice: Challenges for Africa"). It shows how to combine classical machine learning with generative AI to build a screening assistant that is **scalable**, **safe** and **secure** for low-resource settings.

> This is an educational demo built on synthetic data. It is not a medical or diagnostic tool.

## How it works

1. **Two scikit-learn Random Forest models** score a child's assessment results: an *unmitigated* model and a *bias-mitigated* one, shown side by side so the effect of bias is visible.
2. A **trust engine** flags low-confidence cases (for example, late screening at age 12 or above) and implausible inputs.
3. **Gemini** (`gemini-2.5-flash`) turns the model output into plain-language guidance, grounded in the model's numbers rather than guessing.

## Repository layout

| Path | What it is |
| --- | --- |
| `ai_in_practice.ipynb` | Workshop notebook: data strategy, model training, trust and bias checks |
| `bonus_app.py` | Streamlit app that loads the trained models and calls Gemini |
| `requirements.txt` | Python dependencies |
| `.env.example` | Template for your API key |

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

1. Create an API key in [Google AI Studio](https://aistudio.google.com/) and set it in `.env` as `GEMINI_API_KEY`.
2. Run `ai_in_practice.ipynb` (Jupyter, VS Code, Anaconda or Colab) to train the models. It saves `clf_model_1_unmitigated.joblib` and `clf_model_2_mitigated.joblib`, which the app needs.
3. Start the app:

```bash
streamlit run bonus_app.py
```

Streamlit is awkward to run on Google Colab, so run the app locally. Your `.env` file is git-ignored; never commit it.
