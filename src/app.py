
import streamlit as st

try:
    from .llm import generate_response
except ImportError:
    from llm import generate_response


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Campus Intelligence | AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM DESIGN SYSTEM
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background: #101D32;
}

[data-testid="stSidebar"] * {
    color: #E5EDF8;
}

.hero {
    background: linear-gradient(120deg, #101D32, #1B3C61);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero-label {
    color: #8DB9F4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    color: white;
    font-size: 37px;
    font-weight: 800;
    margin: 12px 0;
}

.hero p {
    color: #C6D5E8;
    font-size: 15px;
    max-width: 650px;
}

.metric-card {
    background: white;
    border: 1px solid #E5EAF1;
    border-radius: 14px;
    padding: 18px;
    min-height: 105px;
}

.metric-label {
    color: #718096;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #172B46;
    font-size: 22px;
    font-weight: 800;
    margin-top: 7px;
}

.section-heading {
    color: #172B46;
    font-size: 20px;
    font-weight: 800;
    margin-top: 20px;
}

.answer-card {
    background: white;
    border: 1px solid #DCE6F2;
    border-left: 5px solid #2878D0;
    border-radius: 12px;
    padding: 23px;
    color: #24364B;
    line-height: 1.8;
}

.source-card {
    background: white;
    border: 1px solid #E3EAF2;
    border-radius: 10px;
    padding: 15px;
    margin-bottom: 10px;
}


/* ==========================================
   BUTTONS - SUGGESTED QUESTIONS
========================================== */

div.stButton > button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
    background-color: #FFFFFF !important;
    color: #172B46 !important;
    border: 1px solid #DCE6F2 !important;
    opacity: 1 !important;
    transition: all 0.2s ease;
}

div.stButton > button p,
div.stButton > button span {
    color: #172B46 !important;
    opacity: 1 !important;
}

div.stButton > button:hover {
    background-color: #E8F1FC !important;
    color: #173F70 !important;
    border: 1px solid #2878D0 !important;
    opacity: 1 !important;
}

div.stButton > button:hover p,
div.stButton > button:hover span {
    color: #173F70 !important;
    opacity: 1 !important;
}

div.stButton > button:focus,
div.stButton > button:active {
    color: #172B46 !important;
    opacity: 1 !important;
}


/* ==========================================
   CONVERSATION - TEXT VISIBILITY
========================================== */

.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] strong {
    color: #24364B !important;
    opacity: 1 !important;
}

/* Conversation headings and labels */

.stApp [data-testid="stMarkdownContainer"] strong {
    font-weight: 700;
}

/* Conversation question text */

.stApp [data-testid="stText"] {
    color: #24364B !important;
    opacity: 1 !important;
}

/* ==========================================
   FAQ SOURCE DETAILS
========================================== */

.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stExpander"] [data-testid="stMarkdownContainer"] strong {
    color: #24364B !important;
    opacity: 1 !important;
}

.stApp [data-testid="stExpander"] [data-testid="stCaptionContainer"] {
    color: #718096 !important;
    opacity: 1 !important;
}
div[data-testid="stTextInput"] input {
    border-radius: 10px;
}

.footer {
    color: #8391A5;
    font-size: 12px;
    text-align: center;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "question_input" not in st.session_state:
    st.session_state.question_input = ""


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown("## 🎓 CAMPUS AI")
    st.caption("COLLEGE INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Choose a section",
        [
            "AI Assistant",
            "About the Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Knowledge domains")

    domains = [
        "📘 Admissions",
        "📚 Courses",
        "💳 Fees",
        "🏆 Scholarships",
        "📝 Examinations",
        "📊 Attendance",
        "🏠 Hostel",
        "💼 Placements"
    ]

    for domain in domains:
        st.markdown(f"- {domain}")

    st.divider()

    st.markdown("### System architecture")

    st.caption("Embedding Model")
    st.markdown("**all-MiniLM-L6-v2**")

    st.caption("Vector Search")
    st.markdown("**FAISS**")

    st.caption("Language Model")
    st.markdown("**Gemini 3.8 Flash**")

    st.caption("Inference Engine")
    st.markdown("**Google Gemini API**")

    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("Built with Retrieval-Augmented Generation")


# ==================================================
# 5. MAIN HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <div class="hero-label">CAMPUS INTELLIGENCE / AI SUPPORT</div>
    <h1>Your campus, one conversation away.</h1>
    <p>
        A knowledge-grounded AI assistant designed to help students
        find reliable information about college life, academics,
        admissions, fees, and placements.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 6. PROJECT OVERVIEW PAGE
# ==================================================

if page == "About the Project":

    st.markdown("## About Campus Intelligence")

    st.write(
        "Campus Intelligence is a Retrieval-Augmented Generation "
        "application that answers student questions using a "
        "college FAQ knowledge base."
    )

    st.markdown("### How the AI works")

    steps = [
        ("01", "Question", "Student submits a natural-language question."),
        ("02", "Embedding", "Sentence Transformer converts the question into a vector."),
        ("03", "Retrieval", "FAISS finds semantically similar FAQ records."),
        ("04", "Generation", "Gemini generates an answer using retrieved college FAQ context."),
        ("05", "Grounding", "The application displays the answer and supporting FAQ sources.")
    ]

    for number, heading, description in steps:

        st.markdown(
            f"""
            <div class="source-card">
                <b style="color:#2878D0">{number} · {heading}</b>
                <p style="margin-bottom:0;color:#53657A">{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("### Technology stack")

    col1, col2, col3, col4 = st.columns(4)

    technologies = [
        (col1, "Python", "Core language"),
        (col2, "FAISS", "Vector retrieval"),
        (col3, "Gemini API", "Cloud inference"),
        (col4, "Streamlit", "User interface")
    ]

    for col, name, description in technologies:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{description}</div>
                    <div class="metric-value">{name}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# 7. AI ASSISTANT PAGE
# ==================================================

else:

    # Dashboard metrics
    col1, col2, col3 = st.columns(3)

    metrics = [
        (col1, "KNOWLEDGE BASE", "60 FAQs"),
        (col2, "KNOWLEDGE DOMAINS", "8 Categories"),
        (col3, "AI ENGINE", "Gemini 3.8 Flash")
    ]

    for col, label, value in metrics:

        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        '<div class="section-heading">Ask your college assistant</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Ask a question in your own words. "
        "The AI will search the college knowledge base before responding."
    )

    # Suggested questions
    st.markdown("**Explore popular questions**")

    suggestions = [
        "How can I apply for hostel accommodation?",
        "How can I apply for scholarships?",
        "How can I check my attendance?",
        "How can I know about placement drives?"
    ]

    suggestion_cols = st.columns(2)

    for index, suggestion in enumerate(suggestions):

        with suggestion_cols[index % 2]:

            if st.button(
                suggestion,
                key=f"suggestion_{index}",
                use_container_width=True
            ):
                st.session_state.question_input = suggestion
                st.rerun()

    st.divider()

    # Question input
    with st.form("question_form", clear_on_submit=True):

        question = st.text_input(
            "Your question",
            placeholder="Example: What is the admission process?",
            key="question_input"
        )

        submitted = st.form_submit_button(
            "Ask Campus AI →",
            use_container_width=True,
            type="primary"
        )

    # Generate answer
    if submitted:

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "Searching the knowledge base and generating your answer..."
                ):

                    result = generate_response(question.strip())

                st.session_state.chat_history.insert(
                    0,
                    {
                        "question": question.strip(),
                        "answer": result["answer"],
                        "sources": result["sources"]
                    }
                )

            except Exception as error:

                st.error(
                    "The AI assistant could not generate a response. "
                    "Please verify the Gemini API configuration "
                    "and try again."
                )

                st.caption(f"Technical details: {error}")

    # Display latest answers
    if st.session_state.chat_history:

        st.markdown(
            '<div class="section-heading">Conversation</div>',
            unsafe_allow_html=True
        )

        for index, chat in enumerate(st.session_state.chat_history):

            with st.container(border=True):

                st.markdown("**YOU ASKED**")
                st.write(chat["question"])

                st.markdown("**CAMPUS AI RESPONSE**")

                st.markdown(
                    f"""
                    <div class="answer-card">
                        {chat["answer"]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                with st.expander(
                    f"View supporting FAQ sources ({len(chat['sources'])})"
                ):

                    if chat["sources"]:

                        for faq in chat["sources"]:

                            st.markdown(
                                f"**{faq['id']} · {faq['category']}**"
                            )

                            st.write(f"FAQ: {faq['question']}")

                            st.write(f"Answer: {faq['answer']}")

                            st.caption(
                                "Retrieval similarity: "
                                f"{faq['similarity_score']:.4f}"
                            )

                            st.divider()

                    else:

                        st.info("No FAQ sources were retrieved.")


# ==================================================
# 8. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    CAMPUS INTELLIGENCE · RETRIEVAL-AUGMENTED GENERATION<br>
    Designed for accessible, transparent, knowledge-grounded student support.
</div>
""", unsafe_allow_html=True)
