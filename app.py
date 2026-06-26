import streamlit as st
import streamlit.components.v1 as components
from chatbot_engine import generate_answer

# --- UI CONFIGURATION ---
st.set_page_config(page_title="Industrial AI Agent", page_icon="⚙️", layout="wide")

# --- CUSTOM CSS FOR BETTER UI ---
st.markdown("""
    <style>
    .stButton button { width: 100%; border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)


# --- AUTO-SCROLL FUNCTION ---
def scroll_to_bottom():
    js = """
    <script>
        setTimeout(function() {
            var chatMessages = window.parent.document.querySelectorAll('.stChatMessage');
            if (chatMessages.length > 0) {
                var lastMessage = chatMessages[chatMessages.length - 1];
                lastMessage.scrollIntoView({behavior: 'smooth', block: 'end'});
            }
        }, 100); 
    </script>
    """
    components.html(js, height=0)


# --- SESSION STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "System Online. Awaiting machine data or symptoms..."}
    ]
if "edit_index" not in st.session_state:
    st.session_state.edit_index = None
if "run_edited_query" not in st.session_state:
    st.session_state.run_edited_query = None

st.title("⚙️ Diagnostic Agent")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("Control Panel")
    if st.button("🗑️ Clear Diagnostic History"):
        st.session_state.messages = [
            {"role": "assistant", "content": "System Online. Awaiting machine data or symptoms..."}]
        st.session_state.edit_index = None
        st.session_state.run_edited_query = None
        st.rerun()

    if st.button("🛑 Stop / Reset Generation"):
        st.warning("Generation interrupted.")
        st.session_state.edit_index = None
        st.session_state.run_edited_query = None
        st.rerun()

# --- DISPLAY CHAT HISTORY ---
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        cols = st.columns([0.85, 0.15])

        with cols[0]:
            st.markdown(message["content"])

            # COPY BUTTON: Only for AI responses
            if message["role"] == "assistant" and i > 0:
                with st.expander("📋 Click here to Copy Raw Text"):
                    st.code(message["content"], language="markdown")

        with cols[1]:
            # Edit button only for User messages
            if message["role"] == "user":
                if st.button("📝 Edit", key=f"edit_{i}", help="Edit this prompt"):
                    st.session_state.edit_index = i
                    st.rerun()

# --- EDITING UI ---
if st.session_state.edit_index is not None:
    idx = st.session_state.edit_index
    st.info(f"Editing Message #{idx}")
    new_text = st.text_area("Modify your prompt:", value=st.session_state.messages[idx]["content"])

    # 3 Buttons for total control
    col1, col2, col3 = st.columns([0.25, 0.35, 0.4])
    with col1:
        if st.button("✅ Save & Run"):
            # 1. Truncate history to remove this message and everything after it
            st.session_state.messages = st.session_state.messages[:idx]
            # 2. Trigger the new text to run
            st.session_state.run_edited_query = new_text
            st.session_state.edit_index = None
            st.rerun()

    with col2:
        if st.button("🔄 Cancel & Run Original"):
            # 1. Grab the original text before deleting it
            original_text = st.session_state.messages[idx]["content"]
            # 2. Truncate history
            st.session_state.messages = st.session_state.messages[:idx]
            # 3. Trigger the original text to run
            st.session_state.run_edited_query = original_text
            st.session_state.edit_index = None
            st.rerun()

    with col3:
        if st.button("❌ Close Editor"):
            # Just close the box, don't run or delete anything
            st.session_state.edit_index = None
            st.rerun()

# --- INPUT LOGIC ---
user_input = st.chat_input("E.g., The motor is drawing 9050W...")

# Decide if we are running a brand new input, or a triggered query from the Edit buttons
query_to_run = user_input if user_input else st.session_state.run_edited_query

if query_to_run:
    # 1. Always append the user message (because if it was edited, we deleted the old one!)
    st.session_state.messages.append({"role": "user", "content": query_to_run})

    # 2. Draw the user message immediately so it doesn't look blank
    with st.chat_message("user"):
        st.markdown(query_to_run)

    # 3. Think and generate
    with st.chat_message("assistant"):
        with st.spinner("Analyzing diagnostic rules..."):
            ai_response = generate_answer(query_to_run)

    # 4. Save response, clear trigger, and rerun to render the Copy button
    st.session_state.messages.append({"role": "assistant", "content": ai_response})
    st.session_state.run_edited_query = None
    st.rerun()

# --- FORCE SCROLL ---
scroll_to_bottom()