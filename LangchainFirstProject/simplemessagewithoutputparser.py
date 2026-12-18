from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
message = [
    SystemMessage(content="Translate english to turkish"),
    HumanMessage(content="Hello, what are you doing?"),
]

parser = StrOutputParser()
chain = model | parser

if __name__ == "__main__":
    print(chain.invoke(message))