import torch
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
llm=HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens":256,
        "return_full_text": False,
        "do_sample":False
    },
    model_kwargs={"local_files_only": True}
)
chat_history=[]
model=ChatHuggingFace(llm=llm)
while True:
    user_input=input("you: ")
    chat_history.append(user_input)
    if user_input=="exit":
        break
    result=model.invoke(chat_history)
    chat_history.append(result.content)
    print("AI: ",result.content)
print(chat_history)