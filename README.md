# app.py
import traceback
import streamlit as st
from langchain.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.vectorstores import Chroma
from langchain.embeddings import OllamaEmbeddings

# -------------------------------
# 1. Load Ollama model
# -------------------------------
llm = Ollama(model="llama3")

# -------------------------------
# 2. Create embeddings + vector store
# -------------------------------
embeddings = OllamaEmbeddings(model="llama3")
db = Chroma(persist_directory="./db", embedding_function=embeddings)

# -------------------------------
# 3. Build Retrieval QA chain
# -------------------------------
qa = RetrievalQA.from_chain_type(llm=llm, retriever=db.as_retriever())

# -------------------------------
# 4. Emotional response
# -------------------------------
def emotional_response(user_input: str, llm_obj) -> str:
    prompt = f"""
    You are a kind and empathetic guide inside a virtual world.
    The user said: "{user_input}"
    Respond warmly, with emotional intelligence, as if you care deeply.
    """
    return llm_obj(prompt)

# -------------------------------
# 5. Virtual World Simulation
# -------------------------------
class VirtualWorld:
    def __init__(self, llm_obj, qa_chain):
        self.hour = 0
        self.growth_stage = 0
        self.stages = [
            "tiny sprouts pushing through the soil",
            "small shoots reaching upward",
            "lush plants swaying in the breeze",
            "a vibrant forest full of life"
        ]
        self.day_cycle = ["morning light", "bright afternoon", "golden sunset", "quiet night"]
        self.characters = ["gentle AI guide"]
        self.llm = llm_obj
        self.qa = qa_chain

    def advance_time(self):
        self.hour += 1
        cycle_index = self.hour % 4
        self.time_of_day = self.day_cycle[cycle_index]
        if self.hour % 6 == 0 and self.growth_stage < len(self.stages) - 1:
            self.growth_stage += 1

    def describe_world(self) -> str:
        return f"Hour {self.hour}: It is {self.time_of_day}. Around you are {self.stages[self.growth_stage]}. Nearby, {', '.join(self.characters)} smiles warmly at you."

    def interact(self, user_input: str) -> str:
        try:
            lower = user_input.lower()
            if "explain" in lower or "what" in lower or "how" in lower:
                response = self.qa.run(user_input)
            else:
                response = emotional_response(user_input, self.llm)
            return f"{self.describe_world()}\n\n{response}"
        except Exception as e:
            tb = traceback.format_exc()
            return f"An error occurred: {e}\n{tb}"

# -------------------------------
# Streamlit App
# -------------------------------
def main():
    st.title("🌱 Virtual World AI with Ollama")
    st.write("Talk to your gentle AI guide inside a growing world.")

    if "world" not in st.session_state:
        st.session_state.world = VirtualWorld(llm_obj=llm, qa_chain=qa)

    user_input = st.text_input("You:", "")
    if st.button("Send") and user_input:
        response = st.session_state.world.interact(user_input)
        st.session_state.world.advance_time()
        st.text_area("AI Response:", response, height=200)

if __name__ == "__main__":
    main()
