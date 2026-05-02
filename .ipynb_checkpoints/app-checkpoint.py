import os
from dotenv import load_dotenv
from langchain_cohere import ChatCohere 
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
# (loads COHERE_API_KEY from .env)
# -------------------------------------------------------
load_dotenv()

# Initialize LLM
# Using Cohere chat model with some randomness (temperature)
# -------------------------------------------------------
llm = ChatCohere(model="command-nightly", temperature=0.7)

# Optional: Test if model is working
# -------------------------------------------------------
llm.invoke('hi how are you can you help me')

# Prompt 1: Joke Generator
# -------------------------------------------------------
joke_prompt = PromptTemplate.from_template("Generate a short funny joke on the {topic}")

# LCEL chain: prompt → model → string output
# -------------------------------------------------------
joke_chain = joke_prompt | llm | StrOutputParser()

# Prompt 2: Joke Analyzer
# Takes generated joke and analyzes it
# -------------------------------------------------------
joke_explainer =PromptTemplate.from_template("""Analyze the joke and explain it 
Joke : {joke}""")

# LCEL chain for analysis
# -------------------------------------------------------

joke_explainer_chain = joke_explainer | llm | StrOutputParser()

def run_app():
    topic = input("enter topic for joke")
    joke = joke_chain.invoke({"topic": topic})
    print("Joke:", joke)

    joke_analysis = joke_explainer_chain.invoke({"joke": joke})
    print("\nAnalysis:", joke_analysis)
if __name__ == "__main__":
    run_app()