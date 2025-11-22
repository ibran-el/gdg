import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from dotenv import load_dotenv
import  google.generativeai as genai

# --- Configuration and API Key Loading ---

# 1. Load environment variables from the local .env file
load_dotenv() 
my_api_key = os.getenv("GEMINI_API_KEY")
MODEL_GEMINI_NAME = 'gemini-2.5-flash' # The current stable model alias

# Check API Key
if my_api_key is None:
    st.error("Security Alert: GEMINI_API_KEY not found. Please set it in your local `.env` file.")
    st.stop()
else:
    genai.configure(api_key=my_api_key)

# --- MODEL LOADING ---
MODEL_UNMITIGATED_FILE = 'clf_model_1_unmitigated.joblib'
MODEL_MITIGATED_FILE = 'clf_model_2_mitigated.joblib'

@st.cache_resource
def load_models():
    """Loads both the unmitigated and mitigated machine learning models."""
    try:
        clf_unmitigated = joblib.load(MODEL_UNMITIGATED_FILE)
    except FileNotFoundError:
        st.error(f"Model File Not Found: {MODEL_UNMITIGATED_FILE}. Did you run the training script?")
        st.stop()
    try:
        clf_mitigated = joblib.load(MODEL_MITIGATED_FILE)
    except FileNotFoundError:
        st.error(f"Model File Not Found: {MODEL_MITIGATED_FILE}. Did you run the training script?")
        st.stop()
    return clf_unmitigated, clf_mitigated

clf_unmitigated, clf_mitigated = load_models()
model_gemini = genai.GenerativeModel(MODEL_GEMINI_NAME)

# --- TRUST ENGINE ---

def check_trustworthiness(age, phono, ran_w, ran_l, memory, spelling, vocab, fluency, speed):
    """
    Analyzes input data for low-confidence areas (structural bias) or data entry issues.
    Returns a list of warnings (str).
    """
    warnings = []
    
    # 1. Structural Bias Check (Age Bias injected in training data)
    # The model performs poorly for this group in the training data.
    if age > 12:
        warnings.append("**Structural Bias Alert:** Reduced confidence for late screening (Age > 12). Results should be interpreted with caution.")

    # 2. Data Quality/Consistency Checks
    if phono < 20 or memory < 20 or spelling < 20:
        warnings.append("**Low Score Anomaly:** Extremely low core scores (Phonological/Memory/Spelling) may indicate a need for immediate specialist consultation, regardless of model output.")
        
    if ran_w > 50 or ran_l > 50:
        warnings.append("**Fluency Anomaly:** Very slow Rapid Naming Time scores (> 50s) suggest severe fluency difficulties.")

    if fluency < 40 and spelling > 80:
        warnings.append("**Inconsistent Scores:** Low reading fluency but high spelling score is unusual. Re-verify test results.")
        
    return warnings

# --- STREAMLIT UI SETUP ---

st.title("🧠 Hybrid AI Dyslexia Screening Assistant")
st.markdown("""
This tool demonstrates a hybrid AI approach: an ML model provides a risk score, and the Gemini model provides contextual, professional guidance.
We compare the performance of an **Unmitigated Model** (biased against rare cases) and a **Mitigated Model** (trained to handle class imbalance).
""")
st.divider()

# --- SIDEBAR INPUTS (10 Features) ---
with st.sidebar:
    st.header("Child's Assessment Scores (10 Features)")
    age = st.number_input("1. Age (Years)", 6, 18, 8)
    family_history = st.checkbox("2. Known Family History of Dyslexia", value=False)
    
    st.markdown("##### Core Cognitive Scores (0-100)")
    phonological_score = st.slider("3. Phonological Score", 0.0, 100.0, 50.0)
    verbal_memory_score = st.slider("4. Verbal Memory Score", 0.0, 100.0, 60.0)
    spelling_score = st.slider("5. Spelling Score", 0.0, 100.0, 65.0) 
    vocab_score = st.slider("6. Vocabulary Score", 0.0, 100.0, 70.0) 

    st.markdown("##### Fluency & Speed (Time in Seconds/Words per Minute)")
    word_ran_time = st.slider("7. Word RAN Time (Sec)", 1.0, 60.0, 25.0)
    letter_ran_time = st.slider("8. Letter RAN Time (Sec)", 1.0, 60.0, 30.0)
    reading_fluency = st.slider("9. Reading Fluency (WPM)", 10.0, 200.0, 80.0)
    processing_speed = st.slider("10. Processing Speed", 50.0, 150.0, 100.0)

    st.divider()
    run_btn = st.button("Run Screening & Guidance", type="primary")

# --- MAIN APP LOGIC ---

if run_btn:
    st.header("📊 ML Model Screening Results")
    
    # 1. Prepare Input Data (Must match the 10 trained features and order)
    input_data = pd.DataFrame([[
        age, phonological_score, word_ran_time, letter_ran_time, 
        verbal_memory_score, spelling_score, int(family_history),
        vocab_score, reading_fluency, processing_speed
    ]],
    columns=[
        'Age', 'PhonologicalScore', 'WordRANTime', 'LetterRANTime', 
        'VerbalMemoryScore', 'SpellingScore', 'FamilyHistory',
        'VocabScore', 'ReadingFluency', 'ProcessingSpeed'
    ])

    # 2. Get Predictions from both models
    # Prediction is the probability of class 1 (High Risk)
    prob_unmitigated = clf_unmitigated.predict_proba(input_data)[0][1]
    prob_mitigated = clf_mitigated.predict_proba(input_data)[0][1]
    
    pred_unmitigated = "High Risk" if prob_unmitigated >= 0.5 else "Low Risk"
    pred_mitigated = "High Risk" if prob_mitigated >= 0.5 else "Low Risk"

    # Use the MITIGATED model result for the final advice
    prediction = pred_mitigated
    prob = prob_mitigated

    # 3. Display Comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model 1: Unmitigated (Biased)")
        st.metric("Predicted Risk", pred_unmitigated, delta_color="off")
        st.markdown(f"**Confidence (High Risk):** **{prob_unmitigated:.2%}**")
        st.info("This model is likely to miss rare (High Risk) cases due to data imbalance.")

    with col2:
        st.subheader("Model 2: Mitigated (Balanced)")
        st.metric("Predicted Risk", prediction, delta_color="off")
        st.markdown(f"**Confidence (High Risk):** **{prob:.2%}**")
        st.success("Mitigation (class_weight='balanced') makes this model more reliable for rare High Risk cases.")
        
    st.divider()

    # 4. Run Trust Engine
    warnings = check_trustworthiness(age, phonological_score, word_ran_time, letter_ran_time, verbal_memory_score, spelling_score, vocab_score, reading_fluency, processing_speed)
    
    st.header("🛡️ Trust & Data Quality Check")
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.info("✅ Data quality and structural confidence checks passed.")
        
    st.divider()

    # 5. Generate Guidance (using the Mitigated Model's result)
    st.header("🤖 AI Educational Guidance (Powered by Gemini)")
    st.info("Gemini is providing expert, compassionate advice based on the Mitigated Model's result.")
    
    with st.spinner('Generating Personalized Educational Guidance...'):
        
        # Prepare the comprehensive prompt with all 10 features
        prompt = f'''
        Act as a clinical education specialist focused on early intervention and learning differences.
        
        Child Data Summary (10 Features):
        - Age: {age} | Family History: {'Yes' if family_history else 'No'}
        - Phonological Score: {phonological_score} | Verbal Memory Score: {verbal_memory_score}
        - Spelling Score: {spelling_score} | Vocabulary Score: {vocab_score}
        - Word RAN Time: {word_ran_time}s | Letter RAN Time: {letter_ran_time}s
        - Reading Fluency (WPM): {reading_fluency} | Processing Speed: {processing_speed}

        Model Diagnostic Result (Mitigated Model): {prediction} (Probability: {prob:.2%}).

        Task:
        1. Provide a careful and supportive explanation of the screening result to a parent.
        2. If the risk is High, recommend 3 specific, actionable educational interventions that are tailored to the lowest scores (e.g., if Phonological Score is lowest, focus on sound awareness techniques).
        3. If the risk is Low, provide reassurance and 2 specific tips for continued language and literacy development.
        4. CITE SOURCES: State that the risk score comes from the "Internal ML Screening Model" and the advice comes from "Educational Psychology Principles".
        '''
       
        response = model_gemini.generate_content(prompt)
        st.markdown(response.text)

