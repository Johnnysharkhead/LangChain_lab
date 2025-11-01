from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

# 准备工作：初始化大语言模型（Hugging Face Inference API）
# 请确保您已设置好 HUGGINGFACEHUB_API_TOKEN 环境变量
# 可替换为你有权限访问的模型，如 "mistralai/Mistral-7B-Instruct-v0.2" 等
# 从环境变量获取token，如果没有设置会抛出错误
HUGGINGFACEHUB_API_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if not HUGGINGFACEHUB_API_TOKEN:
    raise ValueError("请设置 HUGGINGFACEHUB_API_TOKEN 环境变量")

endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",  # 模型来源：Hugging Face Hub
    task="text-generation",
    max_new_tokens=512,
    temperature=0.0,
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
)

# ChatHuggingFace: 这是一个 ChatModel（聊天模型包装器）
# 它将 HuggingFaceEndpoint 包装成 LangChain 的 ChatModel 接口
# ChatModel 意味着它遵循 LangChain 的聊天消息格式（可以处理多轮对话）
# ChatModel 与普通 LLM 的区别：
# - LLM: 直接文本输入输出
# - ChatModel: 使用消息格式（SystemMessage, HumanMessage, AIMessage 等）
llm = ChatHuggingFace(llm=endpoint)



from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import RetrievalQA

# 1. Load a document about AI
loader = WebBaseLoader("https://python.langchain.com/v0.2/docs/introduction/")
documents = loader.load()

# 2. Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=30)
chunks = text_splitter.split_documents(documents)

# 3. Set up the embedding model. (Use an embedding model to create vector representations.)
from langchain_huggingface import HuggingFaceEmbeddings
huggingface_embedding_mini = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # 模型名称
    model_kwargs={'device': 'cpu'},  # 使用 CPU（如果有 GPU 可改为 'cuda'）
    encode_kwargs={'normalize_embeddings': True}  # 归一化向量（可选，但推荐）
)
texts = [item.page_content for item in chunks]
print(f"文本数量: {len(texts)}")
print(f"文本内容: {texts[0][:100]}")
embeddings_result = huggingface_embedding_mini.embed_documents(texts)


# 4. Create a vector store
vector_store = Chroma.from_documents(chunks, huggingface_embedding_mini) 

# 5. Create a retriever
retriever = vector_store.as_retriever()

# 6. Define a function to search for relevant information
def search_documents(query, top_k=3):
    """Search for documents relevant to a query"""
    # Use the retriever to get relevant documents (langc hain 1.0+ uses invoke())
    docs = retriever.invoke(query)
    
    # Limit to top_k if specified
    return docs[:top_k]


# 7. Test with a few queries
test_queries = [
    "What is LangChain?",
    "How do retrievers work?",
    "Why is document splitting important?"
]

for query in test_queries:
    print(f"\nQuery: {query}")
    results = search_documents(query)
    # Print the results
    for item in results:
        print(f"Results: {item.page_content}")
        print("--------------------------------")


"""Memory
One of the core utility classes underpinning most (if not all) memory modules is the ChatMessageHistory class. 
This class is a super lightweight wrapper that provides convenience methods for saving HumanMessages and AIMessages, and then fetching both types of messages.
"""

# Import the ChatMessageHistory class from langchain_community.chat_message_histories
from langchain_community.chat_message_histories import ChatMessageHistory

# Set up the language model to use for chat interactions
chat = llm

# Create a new conversation history object
# This will store the back-and-forth messages in the conversation
history = ChatMessageHistory()

# Add an initial greeting message from the AI to the history
# This represents a message that would have been sent by the AI assistant
history.add_ai_message("hi!")

# Add a user's question to the conversation history
# This represents a message sent by the user
history.add_user_message("what is the capital of France?")

print(history.messages)

# You can pass these messages in history to the model to generate a response. 
# The code below is retrieving all messages from the ChatMessageHistory object and passing them to the Llama LLM to generate a contextually appropriate response based on the conversation history.
ai_response = chat.invoke(history.messages)
print(ai_response.content)

history.add_ai_message(ai_response)


"""Conversation buffer
Conversation buffer memory allows for the storage of messages, which you use to extract messages to a variable. 
Consider using conversation buffer memory in a chain, setting `verbose=True` so that the prompt is visible.

"""

# Import ConversationBufferMemory from langchain_classic.memory module
from langchain_classic.memory import ConversationBufferMemory

# Import ConversationChain from langchain_classic.chains module
from langchain_classic.chains import ConversationChain

# Create a conversation chain with the following components:
conversation = ConversationChain(
    # The language model to use for generating responses
    llm=llm,
    
    # Set verbose to True to see the full prompt sent to the LLM, including memory contents
    #verbose=True：调试模式
        #显示发送给 LLM 的完整 prompt（包括历史）
        #便于理解记忆机制如何工作
        #生产环境建议设为 False
    verbose=True,
    
    #memory=ConversationBufferMemory()：记忆存储
        #自动保存所有对话轮次
        #每次新查询时自动将历史上下文添加到 prompt
        #无需手动管理消息列表
    memory=ConversationBufferMemory()
)

print(conversation.invoke(input="Hello, I am a little cat. Who are you?").values)
print(conversation.invoke(input="What is the capital of China?").values)
print(conversation.invoke(input="Who am I?").values)
print(conversation.invoke(input=" 1+3? ").values)



