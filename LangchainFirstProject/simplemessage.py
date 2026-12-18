from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
message = [
    SystemMessage(content="You are a senior software engineer. Speak Turkish"),
    HumanMessage(content="Hello, what are you doing?"),
]

if __name__ == "__main__":
    response = model.invoke(message)
    print(response.text)