import streamlit as st
import numpy as np
import pandas as pd
import fitz  # PyMuPDF
import spacy
from keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# Load the trained ANN model
model = load_model("resume_model.keras")

# Load Spacy model
nlp = spacy.load("en_core_web_sm")

# Initialize label encoder with your trained classes
edu_encoder = LabelEncoder()
edu_encoder.classes_ = np.array(["BCA", "B.Tech", "B.Com", "B.Sc", "MBA", "MCA", "M.Tech"])

# Function to extract information from resume text
def extract_resume_data(text):
    doc = nlp(text)
    data = {
        "Experience": 0,
        "Education": "B.Tech",
        "Skills": 0,
        "Certifications": 0,
        "Projects": 0,
        "Domain": "No"
    }

    # Rule-based parsing for education
    if "M.Tech" in text: data["Education"] = "M.Tech"
    elif "MCA" in text: data["Education"] = "MCA"
    elif "MBA" in text: data["Education"] = "MBA"
    elif "BCA" in text: data["Education"] = "BCA"
    elif "B.Com" in text: data["Education"] = "B.Com"
    elif "B.Sc" in text: data["Education"] = "B.Sc"

    # Approximate experience extraction from years
    for ent in doc.ents:
        if ent.label_ == "DATE" and "year" in ent.text.lower():
            try:
                data["Experience"] = int(ent.text.split()[0])
            except:
                pass

    # Skill, certs, projects detection via keyword matches
    skill_keywords = ["python", "java", "sql", "react", "html", "css", "ml", "tensorflow"]
    cert_keywords = ["certificate", "certified", "course"]
    proj_keywords = ["project", "developed", "built", "created"]

    data["Skills"] = sum(word in text.lower() for word in skill_keywords)
    data["Certifications"] = sum(word in text.lower() for word in cert_keywords)
    data["Projects"] = sum(word in text.lower() for word in proj_keywords)
    data["Domain"] = "Yes" if "frontend" in text.lower() or "developer" in text.lower() else "No"

    return data

# 🧠 Streamlit App UI
st.set_page_config(page_title="Resume Shortlisting App", page_icon="📄")
st.title("📄 Resume Shortlisting using ANN")
st.write("Upload your resume (PDF), and the model will predict if it should be shortlisted.")

# Upload the resume file
uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

if uploaded_file:
    # Extract text using PyMuPDF
    with fitz.open(stream=uploaded_file.read(), filetype="pdf") as doc:
        text = ""
        for page in doc:
            text += page.get_text()

    st.subheader("📄 Extracted Resume Text")
    st.text_area("Resume Content", text, height=200)

    # Parse the resume content
    resume_data = extract_resume_data(text)
    st.subheader("🔍 Extracted Features")
    st.write(resume_data)

    # Prepare input for model
    input_array = np.array([[
        resume_data["Experience"],
        edu_encoder.transform([resume_data["Education"]])[0],
        resume_data["Skills"],
        resume_data["Certifications"],
        resume_data["Projects"],
        1 if resume_data["Domain"] == "Yes" else 0
    ]])

    # Predict with the model
    prediction = model.predict(input_array)[0][0]
    st.subheader("📊 Prediction Result")
    st.metric("Prediction Score", f"{prediction:.2f}")

    # Final verdict
    if prediction >= 0.75:
        st.success("✅ Resume should be shortlisted.")
    else:
        st.warning("❌ Resume should not be shortlisted.")
