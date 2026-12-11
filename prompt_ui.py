import torch
import streamlit as st
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline


@st.cache_resource
def load_model():
    llm = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        task="text-generation",
        pipeline_kwargs={
            "max_new_tokens": 256,
            "temperature": 0.7,
            "do_sample": True,
            "return_full_text": False,
        },
        model_kwargs={"local_files_only": True},
    )
    return ChatHuggingFace(llm=llm)


model = load_model()

st.header("Research tool")
user_input = st.text_input("enter your prompt")

if st.button("Summarize"):
    result = model.invoke(user_input)
    st.write(result.content)
