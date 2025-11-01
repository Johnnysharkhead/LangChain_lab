#!/usr/bin/env python3
"""
ParentDocumentRetriever 演示
注意：这个文件只使用 ParentDocumentRetriever，不依赖 langchain_huggingface
这样可以避免版本冲突
"""

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_classic.storage import InMemoryStore
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings

# ========== 导入 ParentDocumentRetriever 相关组件 ==========
# 
# 1. ParentDocumentRetriever
#    - 作用：实现"父子文档"分层检索策略的高级检索器
#    - 工作原理：
#      * 索引时：将文档分成父文档（大块）和子文档（小块）
#      * 检索时：先搜索子文档找到精确匹配，再返回对应的父文档提供完整上下文
#    - 优势：平衡检索精度（子文档）和上下文完整性（父文档）

# 配置 embedding 模型（使用 Hugging Face 免费模型）
print("=== 配置 Embedding 模型 ===")
huggingface_embedding_mini = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
print("✓ Embedding 模型配置完成\n")

# 加载文档
print("=== 加载文档 ===")
paper_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/96-FDF8f7coh0ooim7NyEQ/langchain-paper.pdf"
loader = PyPDFLoader(paper_url)
document = loader.load()
print(f"✓ PDF 加载完成，共 {len(document)} 页\n")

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
# ========== 重要澄清：vectorstore 存储的是什么？ ==========
#
# ❗ 关键理解：
# - vectorstore（Chroma）存储的是**子文档（child chunks）的 embedding 向量**
# - store（InMemoryStore）存储的是**父文档（parent chunks）的原始文本**（不需要embedding）
#
# collection_name="split_parents"
# - 集合名称：只是一个命名，表示与"父文档拆分"流程相关
# - 但实际存储的是**子文档的 embedding**，不是父文档的embedding
#
# embedding_function=huggingface_embedding_mini
# - 用于生成子文档的 embedding 向量
#
vectorstore = Chroma(
    collection_name="split_parents",  # 集合名称（注意：实际存储的是子文档向量）
    embedding_function=huggingface_embedding_mini  # 用于生成子文档的 embedding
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
# ========== 关键步骤：子文档embeddings存入Chroma DB ==========
#
# 当调用 retriever.add_documents(document) 时，ParentDocumentRetriever 内部会执行以下流程：
#
# 1. **第一步：切分父文档**
#    - 使用 parent_splitter（2000字符）将原始文档切分成大块（父文档）
#    - 每个父文档分配一个唯一ID
#    - 父文档存储到 docstore（InMemoryStore）中，但**不生成embedding**
#
# 2. **第二步：切分子文档**
#    - 对每个父文档，使用 child_splitter（400字符）进一步切分成小块（子文档）
#    - 每个子文档的 metadata 中会保存其所属父文档的ID（parent_doc_id）
#
# 3. **第三步：生成子文档embeddings并存入Chroma（⭐关键步骤⭐）**
#    - 使用 embedding_function（huggingface_embedding_mini）为每个子文档生成embedding向量
#    - 调用 vectorstore.add_documents(子文档列表) 将子文档及其embeddings存入Chroma DB
#    - 这就是子文档embeddings被存储到Chroma的时机和位置
#
# 总结：
# - 子文档embeddings → 存储在 Chroma DB（vectorstore）
# - 父文档原始文本 → 存储在 InMemoryStore（docstore）
# - 通过子文档的metadata中的parent_doc_id，可以在检索时找到对应的父文档
#
retriever.add_documents(document)

# The following code retrieves and counts the number of parent document IDs stored in the document store
parent_count = len(list(store.yield_keys()))
print(f"父文档数量: {parent_count}\n")

# ========== 验证：子文档embeddings已存入Chroma DB ==========
# 通过直接查询Chroma vectorstore，可以验证子文档已经被存储
print("=== 验证子文档已存入Chroma DB ===")
try:
    # 获取Chroma collection中的所有文档ID（这些是子文档的embeddings）
    chroma_data = vectorstore.get()
    child_doc_count = len(chroma_data['ids']) if chroma_data.get('ids') else 0
    print(f"Chroma DB 中的子文档数量: {child_doc_count}")
    print(f"✓ 验证成功：子文档embeddings已存入Chroma DB\n")
except Exception as e:
    # 如果无法直接统计，通过相似性搜索来验证子文档存在
    sample_docs = vectorstore.similarity_search("Langchain", k=1)
    print(f"✓ 验证成功：Chroma DB 中已存储子文档（可通过相似性搜索获取）")
    print(f"  示例子文档长度: {len(sample_docs[0].page_content)} 字符\n")


# Next, we verify that the underlying vector store still retrieves the small chunks.
print("=== 测试检索功能 ===")
query = "Langchain"
print(f"查询: {query}\n")

# 验证向量存储检索小文档块
sub_docs = vectorstore.similarity_search(query)
print(f"子文档（直接向量搜索）:")
print(f"  内容长度: {len(sub_docs[0].page_content)} 字符")
print(f"  内容预览: {sub_docs[0].page_content[:150]}...\n")

# 使用 ParentDocumentRetriever 检索父文档
parent_docs = retriever.invoke(query)
print(f"父文档（通过 ParentDocumentRetriever）:")
print(f"  内容长度: {len(parent_docs[0].page_content)} 字符")
print(f"  内容预览: {parent_docs[0].page_content[:300]}...\n")

