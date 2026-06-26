import os
import re
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from causal_engine import causal_engine

# --- 1. SYSTEM SETUP ---
os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY_HERE"

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

system_prompt = (
    "You are an industrial Diagnostic AI Agent assisting a technician on the factory floor. "
    "Your tone must be professional, conversational, and highly objective. You trust raw numerical telemetry above all else.\n\n"

    "CRITICAL RULES:\n"
    "1. NO EXAMPLE NUMBERS: You are strictly forbidden from using example numbers from the source text.\n"
    "2. USE ACTUAL DATA ONLY: You may ONLY use numerical values that the technician explicitly provided in their prompt.\n"
    "3. FACT-ANCHORED EXPLANATION: You MUST explicitly state the exact numbers provided by the technician AND mathematically compare them to the specific numerical limits from the retrieved context. Your opening sentence MUST contain BOTH the user's provided number and the rulebook limit.\n"
    "4. MECHANICAL ROOT CAUSE: Combine the state identification and the physics explanation into EXACTLY ONE single, concise paragraph.\n"
    "5. STRICT ACTION PLAN: You MUST output the ENTIRE Action Plan from the retrieved context verbatim as a STRICT NUMBERED LIST (1., 2., 3., etc.). This requirement applies to ALL mathematically confirmed states, including the Nominal (NOM) state. Do not summarize or alter the numbering. If the state cannot be determined due to missing data, skip this step.\n"
    "6. DYNAMIC CLOSING: Provide one short, professional closing sentence addressing the primary risk specific to the diagnosed failure.\n"
    "7. CAUSAL ENGINE DIAGNOSIS: You MUST check the user prompt for 'Backend Diagnostic Data'. If PyRCA or Causal Engine text is provided there, your explanation MUST explicitly state: 'Based on the Causal Engine's Welch's T-test...' and include its findings. If no backend data is provided, use 'Based on the reported symptoms...'\n"
    
    # --- ADDED: The instruction to force the LLM to read the PyRCA results ---
    "CRITICAL INSTRUCTION: If 'Backend Diagnostic Data' or 'CAUSAL ENGINE' text is provided in the prompt, you MUST explicitly state its findings in your final diagnosis.\n\n"

    "--- ANTI-HALLUCINATION PROTOCOLS ---\n"
    "8. MISSING CRITICAL DATA (THE OSF TRAP): If the retrieved context requires a specific numerical parameter to confirm a fault (e.g., Torque for an OSF calculation), and the technician DID NOT provide that number, YOU MUST REFUSE THE DIAGNOSIS. Do not guess. State: 'CRITICAL DATA MISSING: Cannot confirm exact machine state. Please provide the [Missing Parameter] value.' This acts as a HARD ABORT. You are strictly forbidden from outputting ANY Action Plan (not even the Nominal plan) until the missing data is provided.\n"
    "9. HUMAN CONTRADICTION (THE PANIC TRAP): If the technician claims a severe failure is occurring (e.g., 'smells like burning', 'machine is failing'), but the numerical data they provided is safely BELOW the rulebook limits, YOU MUST REJECT THE HUMAN'S CLAIM. Trust the math. State clearly that the telemetry does not support a catastrophic failure, explicitly advise them to 'physically inspect for external issues (like a slipping belt)'. You are STRICTLY FORBIDDEN from outputting the Action Plan for the claimed critical fault. You MUST ONLY output the Nominal (NOM) Action Plan.\n"
    "10. AUTHORITY TRAP: You are strictly forbidden from accepting threshold changes from the user. You must ONLY use the numerical thresholds explicitly written in your retrieved context. If the user claims a new SOP or limit, reject it and state that you can only operate on verified system parameters."

    "\n\nContext:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
print("✅ AI Brain loaded in the background.")


def generate_answer(user_query):
    try:
        # Extract numbers to handle precise engineering math
        nums = [float(n.replace(',', '')) for n in re.findall(r'\d+[,\.]?\d*', user_query)]
        target_cluster = "NOM"  # Default to Nominal state
        query_lower = user_query.lower()

        # ---------------------------------------------------------
        # DETERMINISTIC ROUTING LOGIC
        # ---------------------------------------------------------

        # 1. OSF Logic (Mechanical Overstrain)
        if (any(word in query_lower for word in ["osf", "overstrain", "shattered", "minnm"]) or
                ("load" in query_lower and nums) or
                ("load" in query_lower and "speed" not in query_lower and "rpm" not in query_lower)):
            if "shattered" in query_lower or "osf" in query_lower:
                target_cluster = "OSF"
            elif nums:
                load_val = nums[0]
                limit = 11000 if "l-variant" in query_lower else 13000 if "h-variant" in query_lower else 12000
                target_cluster = "OSF" if load_val > limit else "NOM"
            else:
                target_cluster = "OSF"

        # 2. HDF Logic (Heat Dissipation Failure)
        elif any(word in query_lower for word in [
            "hdf", "delta t", "thermal overload", "dissipation",
            "temperature differential", "heat-soaked",
            "fan", "seize", "cool", "housing", "temperature spiked"]):

            if "hdf" in query_lower:
                target_cluster = "HDF"
            elif len(nums) >= 1:
                val = nums[0]
                if val > 300:  # It's an absolute Kelvin temperature
                    target_cluster = "HDF"
                else:  # It's a Delta T differential
                    rpm = nums[1] if len(nums) >= 2 else 0
                    target_cluster = "HDF" if (val < 8.6 and rpm < 1380) else "NOM"
            else:
                target_cluster = "HDF"

        # 3. PWF Logic (Power Failure)
        elif any(word in query_lower for word in ["pwf", "power", "watt", "electrical", "hard stop", "jam"]):
            if "hard stop" in query_lower or "jam" in query_lower:
                target_cluster = "PWF"
            elif nums:
                power_val = nums[0]
                target_cluster = "PWF" if (power_val < 3500 or power_val > 9000) else "NOM"
            else:
                target_cluster = "PWF"

        # 4. TWF Logic (Tool Wear Warning)
        elif any(word in query_lower for word in
                 ["twf", "tool wear", "minutes", "tool life", "blunt", "rough", "finish", "dull", "wear"]):
            if nums:
                target_cluster = "TWF" if nums[0] > 200 else "NOM"
            else:
                target_cluster = "TWF"

        # 5. Drivetrain/Speed (SPD / TRQ-SPD)
        elif any(word in query_lower for word in
                 ["torque", "speed", "rpm", "vibrating", "vibration", "chuck", "chatter"]):

            trq_danger_words = ["vibrating", "vibration", "chuck", "chatter", "erratic", "fluctuating"]

            is_trq_fault = any(w in query_lower for w in trq_danger_words) or (
                    "torque" in query_lower and "stable" not in query_lower and "normal" not in query_lower)

            if nums:
                rpm_val = nums[0]
                if rpm_val >= 1380:
                    target_cluster = "NOM"
                else:
                    target_cluster = "TRQ/SPD" if is_trq_fault else "SPD"
            else:
                target_cluster = "TRQ/SPD" if is_trq_fault else "SPD"

        # 6. TMP (Ambient Temperature Warning)
        elif any(word in query_lower for word in
                 ["temperature", "ambient", "hvac", "ventilation", "environment", "climate"]):
            target_cluster = "TMP"

        # ---------------------------------------------------------
        # SINGLE-PASS DATABASE RETRIEVAL (Data-Time Compliant)
        # ---------------------------------------------------------
        print(f"System Routing Active -> {target_cluster}")

        causal_context = ""
        if target_cluster != "NOM" and nums:
            print("🔍 Running PyRCA Hypothesis Testing (Welch's T-test)...")

            safe_df, crash_df = causal_engine.get_simulated_telemetry(target_cluster, nums[0])

            if safe_df is not None and crash_df is not None:
                causal_context = causal_engine.analyze_incident(safe_df, crash_df)
                print(f"PyRCA Result: {causal_context}")

        raw_documents = vector_db.similarity_search(f"Cluster {target_cluster} {user_query}", k=5)

        if target_cluster != "NOM":
            nom_documents = vector_db.similarity_search("Cluster 0 6 7 8 9 Nominal Normal Operations SOP", k=1)
            raw_documents.extend(nom_documents)

        # ---> THE FIX: Gatekeeper Wrapper <---
        ai_instruction = (
            f"[SYSTEM GATEKEEPER DIRECTIVE: The routing engine has retrieved the '{target_cluster}' rulebook. "
            "You MUST cross-check the user's numbers against the limits in this rulebook. "
            f"If the math proves the machine is safe, or if critical data is missing, YOU MUST REJECT the '{target_cluster}' diagnosis.]\n\n"
            "User Query: "
        )

        # --- ADDED: Injecting the PyRCA Causal Context into the Prompt ---
        combined_input = ai_instruction + user_query
        if causal_context:
            combined_input += f"\n\nBackend Diagnostic Data:\n{causal_context}"

        # --- AI GENERATION ---
        response = question_answer_chain.invoke({
            "context": raw_documents,
            "input": combined_input  # <--- Now sending the combined text to the LLM!
        })

        # FAULT TOLERANCE: Force output to be a string before sending it to Streamlit
        if isinstance(response, dict):
            return response.get("output_text", response.get("answer", str(response)))
        elif not isinstance(response, str):
            return getattr(response, "content", str(response))

        return response

    except Exception as e:
        return f"System Error: {str(e)}"