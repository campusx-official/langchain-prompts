# This file is a small Streamlit user interface for Google Gemini.
#
# Overall flow:
# 1. Load the GOOGLE_API_KEY from the project's .env file.
# 2. Create a LangChain chat-model object configured for Gemini.
# 3. Show a text area and a submit button in the browser.
# 4. When the button is clicked, send the entered text to Gemini.
# 5. Display only the response text in the Streamlit page.
#
# This uses Google's hosted Gemini API, so it needs internet access, a valid
# Google API key, and available API quota. Keep the .env file private and out
# of Git; do not paste API keys into source code.

# os reads environment variables, and Path builds a reliable .env file path.
import os
from pathlib import Path

# Streamlit provides the browser UI; dotenv loads settings from .env;
# ChatGoogleGenerativeAI is LangChain's adapter for Google's Gemini API.
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Find .env beside this Python file, even if the app is launched from another
# working directory. load_dotenv makes its values available through os.getenv.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Set the browser-tab title and the visible page heading.
st.set_page_config(page_title="Gemini Prompt Tool")
st.title("Google Gemini prompt tool")

# Read the key without putting its secret value in the code.
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    # Show a useful message in the app and stop before trying to call Gemini.
    st.error("GOOGLE_API_KEY is missing. Add it to the project's .env file.")
    st.stop()

# Configure the Gemini chat model. This creates the client configuration;
# model.invoke below is the point where a request is sent to Google's API.
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
)

# A form batches the text-area value until the user presses its submit button.
with st.form("gemini_prompt_form"):
    user_input = st.text_area("Enter a question or text to summarize:")
    submitted = st.form_submit_button("Ask Gemini")

# submitted is true after the button is pressed. strip() catches empty input
# and input containing only spaces, so it is not sent to the model.
if submitted:
    if not user_input.strip():
        st.warning("Enter a question or text first.")
    else:
        # Show progress while waiting for the remote API response.
        with st.spinner("Gemini is responding..."):
            try:
                # Send the user's prompt to Gemini and receive a LangChain
                # message. response.text extracts readable text, not metadata.
                response = model.invoke(user_input)
                st.markdown(response.text)
            except Exception as error:
                # Display API/network errors in the UI instead of a traceback.
                st.error(f"Gemini request failed: {error}")
