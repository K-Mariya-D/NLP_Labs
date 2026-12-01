import requests
import gradio as gr
import json

LM_STUDIO_URL = "http://localhost:1234/v1/chat/completions"
MODEL_NAME = "mistralai/mistral-nemo-instruct-2407"
SYSTEM_PROMPT = {
    "role": "system",
    #"content": "Отвечай максимально дружелюбно, используя смайлики"
    "content": "Отвечай грубо, но без мата"
}


def ask_llm(user_message, history):

    messages = [
        SYSTEM_PROMPT,
        *history,
        {
            "role": "user",
            "content": user_message
        }
    ]

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 512
    }

    response = requests.post(
        LM_STUDIO_URL,
        json=payload
    )

    print(json.dumps(payload["messages"],
                     ensure_ascii=False,
                     indent=2))
    print("-"*50)

    response.raise_for_status()
    data = response.json()
    answer = data["choices"][0]["message"]["content"]
    return answer

def chat(message, history):
    bot_answer = ask_llm(message, history)
    return bot_answer

demo = gr.ChatInterface(
    fn=chat,
    title="Локальный ChatGPT",
    description="LM Studio + Gradio"
)

demo.launch()
