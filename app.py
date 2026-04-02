import streamlit as st
import os
import numpy as np
import tempfile
from sentence_transformers import SentenceTransformer, util
import google.generativeai as genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Hire IQ - AI Interviewer",
    page_icon="🎓",
    layout="centered"
)

# --- GEMINI SETUP ---
GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY", os.environ.get("GOOGLE_API_KEY", ""))
genai.configure(api_key=GOOGLE_API_KEY)
gemini = genai.GenerativeModel('gemini-2.0-flash')

# --- SESSION STATE ---
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "interview_started" not in st.session_state:
    st.session_state.interview_started = False
if "round_no" not in st.session_state:
    st.session_state.round_no = 1
if "question_no" not in st.session_state:
    st.session_state.question_no = 0
if "current_question" not in st.session_state:
    st.session_state.current_question = None
if "current_topic" not in st.session_state:
    st.session_state.current_topic = None
if "round_scores" not in st.session_state:
    st.session_state.round_scores = []
if "round_history" not in st.session_state:
    st.session_state.round_history = []
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []
if "eliminated" not in st.session_state:
    st.session_state.eliminated = False
if "completed" not in st.session_state:
    st.session_state.completed = False

ROUNDS_CONFIG = {
    1: {"qs": 5, "pass": 60, "topics": ["OS Basics", "Process Management"]},
    2: {"qs": 4, "pass": 70, "topics": ["Memory Management", "Deadlocks"]},
    3: {"qs": 3, "pass": 80, "topics": ["File Systems", "Disk Scheduling"]}
}

# --- MODELS LOAD ---
@st.cache_resource
def load_models():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    st_model = SentenceTransformer('all-MiniLM-L6-v2')
    return embeddings, st_model

# --- PDF PROCESSING ---
def process_pdfs(uploaded_files, embeddings):
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)

    for i, uploaded_file in enumerate(uploaded_files):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        data = loader.load()
        chunks = text_splitter.split_documents(data)
        for chunk in chunks:
            chunk.metadata['round_no'] = i + 1
        all_chunks.extend(chunks)
        os.unlink(tmp_path)

    return Chroma.from_documents(documents=all_chunks, embedding=embeddings)

# --- QUESTION GENERATOR ---
def generate_question(topic, round_history, vector_db, round_no):
    docs = vector_db.similarity_search(topic, k=2, filter={"round_no": round_no})
    context = " ".join([d.page_content for d in docs])[:400]
    past = "\n- ".join(round_history) if round_history else "None"

    prompt = f"""Topic: {topic}
PDF Context: {context}
Already Asked (DO NOT repeat):
- {past}

Generate exactly ONE short technical interview question based on topic and context.
Return ONLY the question, nothing else."""

    response = gemini.generate_content(prompt)
    question = response.text.strip().split("\n")[0].strip()
    round_history.append(question)
    return question

# --- EVALUATOR ---
def get_evaluation(user_ans, question, vector_db, round_no, st_model):
    try:
        docs = vector_db.similarity_search(question, k=3, filter={"round_no": round_no})
        ref_text = " ".join([d.page_content for d in docs])[:500]

        # Cosine Similarity
        emb1 = st_model.encode(user_ans, convert_to_tensor=True)
        emb2 = st_model.encode(ref_text, convert_to_tensor=True)
        sim_score = float(util.cos_sim(emb1, emb2)) * 100

        # Gemini as Judge
        judge_prompt = f"""You are an expert technical interview evaluator.

Evaluation Criteria:
- Correctness (40 points): Is the answer technically accurate?
- Completeness (30 points): Are all key points covered?
- Clarity (30 points): Is the explanation clear?

Scoring Guide:
- Vague or wrong answers → 20-40
- Partially correct → 40-65
- Good technical answer → 65-82
- Excellent with examples → 82-100

Question: {question}
Student Answer: {user_ans}
Reference Material: {ref_text}

Return ONLY a single number between 0-100. Nothing else."""

        response = gemini.generate_content(judge_prompt)
        raw = response.text.strip()
        digits = ''.join(filter(str.isdigit, raw[:5]))
        llm_score = min(100, float(digits)) if digits else sim_score

        final = (0.3 * sim_score) + (0.7 * llm_score)
        return round(final, 2), round(sim_score, 2), round(llm_score, 2)

    except Exception as e:
        print(f"Eval Error: {e}")
        return 0.0, 0.0, 0.0

# ====================
# --- MAIN UI ---
# ====================

st.title("🎓 Hire IQ — AI Interview System")
st.caption("Powered by Gemini 2.0 Flash + RAG")

# --- STEP 1: PDF UPLOAD ---
if not st.session_state.interview_started:
    st.markdown("### 📂 Teeno Rounds ke PDFs Upload Karo")
    st.info("⚠️ PDFs same order mein upload karo — Round 1, Round 2, Round 3")

    uploaded_files = st.file_uploader(
        "3 PDFs upload karo",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files and len(uploaded_files) == 3:
        if st.button("🚀 Interview Start Karo"):
            embeddings, st_model = load_models()
            st.session_state.st_model = st_model

            with st.spinner("📄 PDFs process ho rahi hain..."):
                st.session_state.vector_store = process_pdfs(uploaded_files, embeddings)

            with st.spinner("❓ Pehla question generate ho raha hai..."):
                topic = ROUNDS_CONFIG[1]["topics"][0]
                q = generate_question(
                    topic, [],
                    st.session_state.vector_store, 1
                )
                st.session_state.current_question = q
                st.session_state.current_topic = topic
                st.session_state.interview_started = True
            st.rerun()

    elif uploaded_files and len(uploaded_files) != 3:
        st.warning("⚠️ Exactly 3 PDFs chahiye!")

# --- STEP 2: INTERVIEW ---
elif not st.session_state.eliminated and not st.session_state.completed:
    round_no = st.session_state.round_no
    cfg = ROUNDS_CONFIG[round_no]

    # Header metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("🏆 Round", f"{round_no}/3")
    col2.metric("❓ Question", f"{st.session_state.question_no + 1}/{cfg['qs']}")
    col3.metric("🎯 Pass Mark", f"{cfg['pass']}%")
    st.markdown("---")

    # Chat history
    for log in st.session_state.chat_log:
        with st.chat_message(log["role"]):
            st.write(log["content"])

    # Current question
    with st.chat_message("assistant"):
        st.write(f"**[{st.session_state.current_topic}]** {st.session_state.current_question}")

    # Answer input
    user_ans = st.chat_input("Apna jawab likho...")

    if user_ans:
        with st.spinner("⏳ Evaluate ho raha hai..."):
            score, sim, llm = get_evaluation(
                user_ans,
                st.session_state.current_question,
                st.session_state.vector_store,
                round_no,
                st.session_state.st_model
            )

        # Update chat log
        st.session_state.chat_log.append({
            "role": "assistant",
            "content": f"**[{st.session_state.current_topic}]** {st.session_state.current_question}"
        })
        st.session_state.chat_log.append({
            "role": "user",
            "content": user_ans
        })
        st.session_state.chat_log.append({
            "role": "assistant",
            "content": f"📊 Score: **{score}%** | Similarity: {sim}% | LLM Judge: {llm}%"
        })

        st.session_state.round_scores.append(score)
        st.session_state.question_no += 1

        # Round complete?
        if st.session_state.question_no >= cfg["qs"]:
            avg = round(np.mean(st.session_state.round_scores), 2)

            if avg < cfg["pass"]:
                st.session_state.eliminated = True
                st.session_state.final_avg = avg
                st.session_state.final_round = round_no
            elif round_no == 3:
                st.session_state.completed = True
                st.session_state.final_avg = avg
            else:
                # Next round
                next_round = round_no + 1
                st.session_state.round_no = next_round
                st.session_state.question_no = 0
                st.session_state.round_scores = []
                st.session_state.round_history = []
                next_cfg = ROUNDS_CONFIG[next_round]
                topic = next_cfg["topics"][0]
                q = generate_question(
                    topic, [],
                    st.session_state.vector_store,
                    next_round
                )
                st.session_state.current_question = q
                st.session_state.current_topic = topic
        else:
            # Next question
            topic = cfg["topics"][st.session_state.question_no % len(cfg["topics"])]
            q = generate_question(
                topic,
                st.session_state.round_history,
                st.session_state.vector_store,
                round_no
            )
            st.session_state.current_question = q
            st.session_state.current_topic = topic

        st.rerun()

# --- STEP 3: RESULT ---
elif st.session_state.eliminated:
    st.error(f"❌ ELIMINATED!")
    st.metric("Round", st.session_state.final_round)
    st.metric("Tera Score", f"{st.session_state.final_avg}%")
    st.metric("Pass Mark Tha", f"{ROUNDS_CONFIG[st.session_state.final_round]['pass']}%")
    if st.button("🔄 Dobara Try Karo"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

elif st.session_state.completed:
    st.success("🏆 CONGRATULATIONS! Teeno rounds pass kar liye!")
    st.balloons()
    st.metric("Final Score", f"{st.session_state.final_avg}%")
    if st.button("🔄 Naya Interview"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()