from dotenv import load_dotenv
from langchain.chat_models.base import init_chat_model
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()

llm = HuggingFaceEndpoint(
    model="Qwen/Qwen3-0.6B",
    task="text-generation",
    max_new_tokens=512,
    provider="auto",
)

raw_model = ChatHuggingFace(llm=llm)


# model = init_chat_model("poolside/laguna-xs.2:free", model_provider="openrouter")

model = init_chat_model("google_genai:gemini-3.1-flash-lite-preview")

from search_utils import grep_search

# Provide a list of all available tools
tools = [grep_search]

# Expose base model and a version with tools bound
# Nodes can choose which one to use
model_with_tools = model.bind_tools(tools)
