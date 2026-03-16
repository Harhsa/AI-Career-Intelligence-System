import streamlit as st
import PyPDF2
import pickle
import re
from sklearn.metrics.pairwise import cosine_similarity

# Load ML model and vectorizer
model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

st.set_page_config(page_title="AI Career Intelligence System", layout="wide")

st.title("🚀 Universal AI Career Intelligence System")
st.write(
"""
Analyze how well your resume matches a job description using AI.

This system performs:
- Resume parsing
- Job role detection
- Skill matching
- Skill gap detection
- AI reasoning
"""
)

# Upload resume
resume_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])

# Job description input
job_description = st.text_area("📋 Paste Job Description")


# -------- Resume Text Extraction --------
def extract_text(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text


# -------- Keyword Extraction --------
def extract_keywords(text):

    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())

    words = [w for w in words if len(w) > 4]

    return list(set(words))


# -------- AI Reasoning Generator --------
def generate_ai_reasoning(score, matched, missing):

    explanation = ""

    if score > 75:
        explanation += "Your resume shows a strong alignment with the job description. "

    elif score > 40:
        explanation += "Your resume partially aligns with the job description. "

    else:
        explanation += "Your resume currently has low alignment with the job description. "

    if len(matched) > 0:
        explanation += "Key strengths include skills such as "
        explanation += ", ".join(matched[:5]) + ". "

    if len(missing) > 0:
        explanation += "However, the job description emphasizes skills like "
        explanation += ", ".join(missing[:5]) + " which are not strongly present in your resume. "

    explanation += "Improving these areas could significantly increase your compatibility with this role."

    return explanation


# -------- Analyze Button --------
if st.button("🔍 Analyze Resume"):

    if resume_file and job_description:

        with st.spinner("Analyzing resume using AI..."):

            resume_text = extract_text(resume_file)

            # Detect role
            jd_vec = vectorizer.transform([job_description])
            role = model.predict(jd_vec)[0]

            resume_vec = vectorizer.transform([resume_text])

            score = cosine_similarity(resume_vec, jd_vec)[0][0]
            score = round(score * 100, 2)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("🎯 Detected Job Role")
                st.success(role)

            with col2:
                st.subheader("📊 Resume Match Score")
                st.progress(int(score))
                st.write(f"### {score}%")

            st.divider()

            # Extract keywords
            jd_keywords = extract_keywords(job_description)
            resume_keywords = extract_keywords(resume_text)

            matched = list(set(jd_keywords) & set(resume_keywords))
            missing = list(set(jd_keywords) - set(resume_keywords))

            col3, col4 = st.columns(2)

            with col3:
                st.subheader("✅ Matched Skills")
                if matched:
                    st.write(matched[:20])
                else:
                    st.write("No strong skill matches detected.")

            with col4:
                st.subheader("❌ Missing Skills")
                if missing:
                    st.write(missing[:20])
                else:
                    st.write("No major missing skills detected.")

            st.divider()

            # AI Reasoning
            st.subheader("🤖 AI Reasoning")

            reasoning = generate_ai_reasoning(score, matched, missing)

            st.info(reasoning)

            st.divider()

            # Recommendations
            st.subheader("💡 Recommendations")

            if len(missing) > 0:

                for skill in missing[:10]:
                    st.write(f"• Consider adding projects or experience related to **{skill}**")

            else:
                st.success("Your resume already matches most job requirements.")

    else:

        st.warning("⚠️ Upload a resume and paste a job description.")