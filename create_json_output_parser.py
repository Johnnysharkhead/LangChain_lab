from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

# 准备工作：初始化大语言模型（Hugging Face Inference API）
# 请确保您已设置好 HUGGINGFACEHUB_API_TOKEN 环境变量
# 可替换为你有权限访问的模型，如 "mistralai/Mistral-7B-Instruct-v0.2" 等
HUGGINGFACEHUB_API_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if not HUGGINGFACEHUB_API_TOKEN:
    raise ValueError("请设置 HUGGINGFACEHUB_API_TOKEN 环境变量")

endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",  # 模型来源：Hugging Face Hub
    task="text-generation",
    max_new_tokens=256,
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


from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

# Create your JSON parser
json_parser = JsonOutputParser()

# Create the format instructions
format_instructions_input = """
RESPONSE FORMAT: Return ONLY a single JSON object—no markdown, no examples, no extra keys.  It must look exactly like:
{
  "title": "movie title",
  "director": "director name",
  "year": 2000,
  "genre": "movie genre"
}
IMPORTANT: Your response must be *only* that JSON.  Do NOT include any illustrative or example JSON.
"""
# Create movie name input
movie_name_input = "The Matrix"


# Create prompt template with instructions
prompt_template = PromptTemplate(
    # 提示模板：你是一个 JSON 助手。任务：生成关于电影 "{movie_name}" 的信息，以 JSON 格式返回。{format_instructions}
    template="""You are a JSON-only assistant.
             Task: Generate info about the movie "{movie_name}" in JSON format.
             {format_instructions}
             """,
             
    input_variables=["movie_name"], # 输入变量：电影名称(动态变量)
    partial_variables={"format_instructions": format_instructions_input}, # 输出格式指令(静态变量)
)

# Create the chain
movie_chain = prompt_template | llm | json_parser

# Test with a movie name

result = movie_chain.invoke({"movie_name": movie_name_input})

# Print the structured result
print("Parsed result:")
print(f"Title: {result['title']}")
print(f"Director: {result['director']}")
print(f"Year: {result['year']}")
print(f"Genre: {result['genre']}")


"""
Document object
"""

# Import the Document class from langchain_core.documents module
# Document is a container for text content with associated metadata
from langchain_core.documents import Document

# Create a Document instance with:
# 1. page_content: The actual text content about Python
# 2. metadata: A dictionary containing additional information about this document
Document(page_content=
        """Python is an interpreted high-level general-purpose programming language.
        Python's design philosophy emphasizes code readability with its notable use of significant indentation.""",
        # metadata: A dictionary containing additional information about this document(optional)
        metadata={
            'my_document_id' : 234234,                      # Unique identifier for this document
            'my_document_source' : "About Python",          # Source or title information
            'my_document_create_time' : 1680013019          # Unix timestamp for document creation (March 28, 2023)
        })

# LangChain offers over 100 distinct document loaders, along with integrations with other major providers, such as AirByte and Unstructured. 
# These integrations enable loading of all kinds of documents (HTML, PDF, code) from various locations including private Amazon S3 buckets, as well as from public websites).



"""
PDF loader
"""

# Import the PyPDFLoader class from langchain_community's document_loaders module
# This loader is specifically designed to load and parse PDF files
from langchain_community.document_loaders import PyPDFLoader

# Create a PyPDFLoader instance by passing the URL of the PDF file
# The loader will download the PDF from the specified URL and prepare it for loading
loader = PyPDFLoader("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/96-FDF8f7coh0ooim7NyEQ/langchain-paper.pdf")

# Call the load() method to:
# 1. Download the PDF if needed
# 2. Extract text from each page
# 3. Create a list of Document objects, one for each page of the PDF
# Each Document will contain the text content of a page and metadata including page number
document = loader.load()

print(f"Number of pages in the PDF: {len(document)}")

print(document[0].page_content[:300])





"""
Text splitter

CharacterTextSplitter is the simplest method of splitting the content. These splits are based on characters (by default "\n\n") and measures chunk length by number of characters.
"""

# LangChain has built-in document transformers that ease the process of splitting, combining, filtering, and otherwise manipulating documents.
# They split the text into small, semantically meaningful chunks (often sentences).
# They start combining these small chunks of text into a larger chunk until you reach a certain size (as measured by a specific function).
# After the combined text reaches the new chunk's size, make that chunk its own piece of text and then start creating a new chunk of text with some overlap to keep context between chunksCharacterTextSplitter is the simplest method of splitting the content. These splits are based on characters (by default "\n\n") and measures chunk length by number of characters.


# Import the CharacterTextSplitter class from langchain_text_splitters module
# Text splitters are used to divide large texts into smaller, manageable chunks
from langchain_text_splitters import CharacterTextSplitter

# Create a CharacterTextSplitter with specific configuration:
# - chunk_size=200: Each chunk will contain approximately 200 characters
# - chunk_overlap=20: Consecutive chunks will overlap by 20 characters to maintain context
# - separator="\n": Text will be split at newline characters when possible
text_splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20, separator="\n")

# Split the previously loaded document (PDF or other text) into chunks
# The split_documents method:
# 1. Takes a list of Document objects
# 2. Splits each document's content based on the configured parameters
# 3. Returns a new list of Document objects where each contains a chunk of text
# 4. Preserves the original metadata for each chunk
chunks = text_splitter.split_documents(document)

# Print the total number of chunks created
# This shows how many smaller Document objects were generated from the original document(s)
# The number depends on the original document length and the chunk_size setting
print(len(chunks))

# Print the first chunk's content and metadata
print(chunks[5].page_content)
print("--------------------------------")
print(chunks[6].page_content)
print(len(chunks[6].page_content))

print("--------------------------------")
print(chunks[0].metadata)




"""Working with Document Loaders and Text Splitters"""

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

# Load the LangChain paper
paper_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/96-FDF8f7coh0ooim7NyEQ/langchain-paper.pdf"
pdf_loader = PyPDFLoader(paper_url)
pdf_document = pdf_loader.load()

# Load content from LangChain website
web_url = "https://python.langchain.com/v0.2/docs/introduction/"
web_loader = WebBaseLoader(web_url)
web_document = web_loader.load()

# Create two different text splitters
splitter_1 = CharacterTextSplitter(chunk_size=300, chunk_overlap=30, separator="\n")
splitter_2 = CharacterTextSplitter(chunk_size=100, chunk_overlap=20, separator="\n")  # Create a different splitter with different parameters  # pyright: ignore[reportUndefinedVariable]

# Apply both splitters to the same PDF document
chunks_1 = splitter_1.split_documents(pdf_document)
chunks_2 = splitter_2.split_documents(pdf_document)

# Define a function to display document statistics
def display_document_stats(docs, name):
    """Display statistics about a list of document chunks"""
    total_chunks = len(docs)
    total_chars = sum(len(doc.page_content) for doc in docs)
    avg_chunk_size = total_chars / total_chunks if total_chunks > 0 else 0
    
    # Count unique metadata keys across all documents
    all_metadata_keys = set()
    for doc in docs:
        all_metadata_keys.update(doc.metadata.keys())
    
    # Print the statistics
    print(f"\n=== {name} Statistics ===")
    print(f"Total number of chunks: {total_chunks}")
    print(f"Average chunk size: {avg_chunk_size:.2f} characters")
    print(f"Metadata keys preserved: {', '.join(all_metadata_keys)}")
    
    if docs:
        print("\nExample chunk:")
        example_doc = docs[min(5, total_chunks-1)]  # Get the 5th chunk or the last one if fewer
        print(f"Content (first 150 chars): {example_doc.page_content[:150]}...")
        print(f"Metadata: {example_doc.metadata}")
        
        # Calculate length distribution
        lengths = [len(doc.page_content) for doc in docs]
        min_len = min(lengths)
        max_len = max(lengths)
        print(f"Min chunk size: {min_len} characters")
        print(f"Max chunk size: {max_len} characters")

# Display stats for both chunk sets
display_document_stats(chunks_1, "Splitter 1")
display_document_stats(chunks_2, "Splitter 2")



"""Embedding models"""

from langchain_huggingface import HuggingFaceEmbeddings
# 配置：使用轻量级模型（推荐用于快速测试）
huggingface_embedding_mini = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # 模型名称
    model_kwargs={'device': 'cpu'},  # 使用 CPU（如果有 GPU 可改为 'cuda'）
    encode_kwargs={'normalize_embeddings': True}  # 归一化向量（可选，但推荐）
)
texts = [item.page_content for item in chunks] 
print(f"文本数量: {len(texts)}")

embeddings_result = huggingface_embedding_mini.embed_documents(texts)
print(f"embeddings_result的维度: {len(embeddings_result[0])}")
print(f"第一个文本的 embedding (前5维): {embeddings_result[0][:5]}")




"""Vector stores
One of the most common ways to store and search over unstructured data is to embed the text data and store the resulting embedding vectors, 
and then at query time to embed the unstructured query and retrieve the embedding vectors that are 'most similar' to the embedded query. 
You can use a vector store to store embedded data and perform vector search for you.
"""
from langchain_chroma import Chroma
# Create a Chroma vector store from the chunks and the embedding model
docsearch = Chroma.from_documents(chunks, huggingface_embedding_mini) 
# Perform a similarity search for the query
query = "What is Langchain?"
docs = docsearch.similarity_search(query)
print(f"搜索结果数量: {len(docs)}")
print(f"最相似的搜索结果是: {docs[0].page_content}")



"""Vector store-backed retrievers"""
# Use the docsearch vector store as a retriever
# This converts the vector store into a retriever interface that can fetch relevant documents
retriever = docsearch.as_retriever()

# Invoke the retriever with the query "Langchain"
# This will:
# 1. Convert the query text "Langchain" into an embedding vector
# 2. Perform a similarity search in the vector store using this embedding
# 3. Return the most semantically similar documents to the query
docs = retriever.invoke("Langchain")

# Access the first (most relevant) document from the retrieval results
# This returns the full Document object including:
# - page_content: The text content of the document
# - metadata: Any associated metadata like source, page numbers, etc.
# The returned document is the one most semantically similar to "Langchain"
docs[0]



"""Parent document retrievers

ParentDocumentRetriever`是在构建检索增强生成（RAG）系统时，为了解决一个核心矛盾而设计的一种高级检索策略。

### 核心矛盾：文档切分的困境

在为 RAG 系统准备数据时，我们通常需要将长文档切分成小块（Chunks），但这里存在两个相互冲突的目标：[1][7]

1.  **追求高检索精度**：我们希望文本块足够小、语义足够集中。这样，生成的嵌入（Embedding）向量才能精确地表达这一小段文本的核心含义。如果文本块过长，包含了太多不同的主题，其嵌入向量就会变得“模糊”或“平均化”，导致检索相关文本块的准确度下降。
2.  **保证上下文完整性**：我们希望提供给大语言模型（LLM）的文本块足够长，以包含完整的上下文。如果只给 LLM 一些零碎的片段，它可能无法理解问题的背景，从而生成不完整或不准确的答案。

简单来说，小文本块有利于检索，但不利于生成；大文本块有利于生成，但不利于检索。

### ParentDocumentRetriever 的解决方案

`ParentDocumentRetriever` 通过一种“先查小后返大”的巧妙机制，完美地平衡了上述矛盾。其工作原理可以分为两个阶段：**索引阶段**和**检索阶段**。

#### 1. 索引阶段 (Indexing)

在添加文档时，`ParentDocumentRetriever` 会进行两次切分：[9][8]

*   **父文档 (Parent Documents)**：首先，使用一个 `parent_splitter` 将原始文档分割成较大的、保留了充足上下文的“父区块”。这些父区块本身**不会**被向量化，而是被存储在一个简单的键值对存储（docstore）中，等待后续被调用
*   **子文档 (Child Documents)**：然后，再用一个 `child_splitter` 将每个“父区块”进一步分割成更小的、语义更集中的“子区块”。
*   **向量化和存储**：系统只会为这些小的“子区块”创建嵌入向量，并将这些向量存储在向量数据库（如 Chroma, FAISS）中。最关键的是，每个子区块都会带有一个指向其所属“父区块”的ID


#### 2. 检索阶段 (Retrieval)

当用户提出一个查询（Query）时：

1.  系统将用户的查询转换成一个嵌入向量。
2.  用这个查询向量在向量数据库中进行相似性搜索，找到最相关的**子区块**。
3.  `ParentDocumentRetriever` 并不会直接返回这些找到的零碎子区块。相反，它会提取这些子区块元数据中存储的**父区块ID**
4.  最后，它根据这些ID从文档存储（docstore）中提取出完整的**父区块**，并将这些包含丰富上下文的父区块返回给大语言模型。

"""

from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.storage import InMemoryStore

# Set up two different text splitters for a hierarchical splitting approach:

# 1. Parent splitter creates larger chunks (2000 characters)
# This is used to split documents into larger, more contextually complete sections
parent_splitter = CharacterTextSplitter(chunk_size=2000, chunk_overlap=20, separator='\n')

# 2. Child splitter creates smaller chunks (400 characters)
# This is used to split the parent chunks into smaller pieces for more precise retrieval
child_splitter = CharacterTextSplitter(chunk_size=400, chunk_overlap=20, separator='\n')

# Create a Chroma vector store with:
# - A specific collection name "split_parents" for organization
# 
# ========== 这行代码详解 ==========

# collection_name="split_parents"
# - 集合名称：类似于数据库中的表名
# - 用于组织和管理不同类别的向量数据
# - "split_parents" 表示这个集合存储的是"父文档"的向量
# - 可以创建多个集合存储不同类型的数据
#
# embedding_function=huggingface_embedding_mini
# - 指定用于生成 embedding 向量的函数/模型
# - huggingface_embedding_mini: 之前配置的 Hugging Face embedding 模型
# - 作用：
#   1. 当向 Chroma 添加文档时，自动使用这个模型将文档文本转换为向量
#   2. 当执行查询时，自动使用这个模型将查询文本转换为向量
#   3. 确保所有向量都在同一个向量空间中，才能进行相似性比较
#
# 工作流程：
# 1. 添加文档 -> embedding_function 生成向量 -> 存储到 Chroma
# 2. 查询文档 -> embedding_function 生成查询向量 -> 在 Chroma 中搜索相似向量
#
vectorstore = Chroma(
    collection_name="split_parents",  # 集合名称：存储"父文档"向量
    embedding_function=huggingface_embedding_mini  # embedding 模型：用于生成向量
)

# Set up an in-memory storage layer for the parent documents
# This will store the larger chunks that provide context, but won't be directly embedded
store = InMemoryStore()

# Create a ParentDocumentRetriever instance that implements hierarchical document retrieval
retriever = ParentDocumentRetriever(
    # The vector store where child document embeddings will be stored and searched
    # This Chroma instance will contain the embeddings for the smaller chunks
    vectorstore=vectorstore,
    
    # The document store where parent documents will be stored
    # These larger chunks won't be embedded but will be retrieved by ID when needed
    docstore=store,
    
    # The splitter used to create small chunks (400 chars) for precise vector search
    # These smaller chunks are embedded and used for similarity matching
    child_splitter=child_splitter,
    
    # The splitter used to create larger chunks (2000 chars) for better context
    # These parent chunks provide more complete information when retrieved
    parent_splitter=parent_splitter,
)

# Add the documents to the retriever
retriever.add_documents(document)
# The following code retrieves and counts the number of parent document IDs stored in the document store
len(list(store.yield_keys()))
# Next, we verify that the underlying vector store still retrieves the small chunks.
sub_docs = vectorstore.similarity_search("Langchain")
print(f"子文档内容: {sub_docs[0].page_content}")
print("--------------------------------")

#And then retrieve the relevant large chunk.
parent_docs = retriever.invoke("Langchain")
print(f"父文档内容: {parent_docs[0].page_content}")
print("--------------------------------")


"""Retrieval Q&A
Now that you understand how to retrieve information from a document, 
you might be interested in exploring some more exciting applications.
For instance, you could have the Language Model (LLM) read the paper and summarize it for you, 
or create a QA bot that can answer your questions based on the paper.
"""

from langchain_classic.chains import RetrievalQA

qa = RetrievalQA.from_chain_type(
    # The language model to use for generating answers
    llm=llm,
    
    #chain_type="stuff"：文档处理方式
        #"stuff"：将所有检索到的文档拼接成一个长文本，一次性输入LLM
        #优点：简单，能利用全部上下文
        #缺点：文档多时可能超出模型长度限制
        #其他类型："map_reduce"（分块处理再合并）、"refine"（迭代优化）
    chain_type="stuff",
    
    #retriever=docsearch.as_retriever()：检索器
        #将向量数据库（Chroma）转换为检索器接口
        #接收查询，返回最相关的文档片段
    retriever=docsearch.as_retriever(),
    
#   return_source_documents=False：返回值控制
        #False：只返回生成的答案
        #True：同时返回答案和源文档（便于追踪来源）
    return_source_documents=False
)

# Define a query to test the QA system
# This question asks about the main topic of the paper
query = "what is this paper discussing?"

#工作流程：
#1.检索阶段：qa.invoke(query) 内部调用 retriever.invoke(query)
    #将查询转换为 embedding 向量
    #在向量库中搜索最相关的文档片段
    #返回 top-k 个相关文档
#2.文档组合：使用 "stuff" 方法
    #将所有检索到的文档拼接成一个长文本
    #格式通常为：context: {文档1} {文档2} ...
#3.生成答案：
    #将问题与组合后的文档上下文一起输入LLM
    #LLM基于上下文生成答案
    #返回答案（由于 return_source_documents=False，不包含源文档）

#与之前的 retriever 的区别
#docsearch.similarity_search()：只做向量检索，返回相关文档片段
#retriever.invoke()：检索文档片段
#qa.invoke()：检索 + LLM生成，返回最终答案

print(qa.invoke(query))
