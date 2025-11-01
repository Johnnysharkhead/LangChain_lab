#!/usr/bin/env python3
"""
Hugging Face Embeddings 使用示例：展示如何使用免费的 Hugging Face embedding 模型
"""

# ========== 方式1：使用 langchain_huggingface（推荐，新版本） ==========
# 注意：新版本的 LangChain 推荐使用 langchain_huggingface 包
# 安装：pip install langchain-huggingface sentence-transformers

from langchain_huggingface import HuggingFaceEmbeddings

# Hugging Face 免费且流行的 embedding 模型推荐：
# 
# 1. sentence-transformers/all-MiniLM-L6-v2 (推荐)
#    - 体积小（80MB），速度快
#    - 适合英文文本
#    - 384 维向量
#
# 2. sentence-transformers/all-mpnet-base-v2 (高质量)
#    - 质量更高，但体积较大（420MB）
#    - 适合英文文本
#    - 768 维向量

print("=== 配置 Hugging Face Embedding 模型 ===\n")

# 配置1：使用轻量级模型（推荐用于快速测试）
huggingface_embedding_mini = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",  # 模型名称
    model_kwargs={'device': 'cpu'},  # 使用 CPU（如果有 GPU 可改为 'cuda'）
    encode_kwargs={'normalize_embeddings': True}  # 归一化向量（可选，但推荐）
)

print("✓ 模型1配置完成: all-MiniLM-L6-v2 (轻量级，英文)")
print()


# 配置2：使用高质量模型
huggingface_embedding_high_quality = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

print("✓ 模型3配置完成: all-mpnet-base-v2 (高质量，英文)")
print()



# ========== 使用示例 ==========
print("=== 使用示例 ===\n")

# 测试文本
texts = [
    "Python is a programming language",
    "机器学习和人工智能",
    "Natural language processing"
]

# 生成 embeddings
print("正在生成 embeddings...")
embeddings = huggingface_embedding_mini.embed_documents(texts)

print(f"✓ 成功生成 {len(embeddings)} 个 embeddings")
print(f"  每个向量的维度: {len(embeddings[0])}")
print(f"  第一个文本的 embedding (前10维): {embeddings[0][:10]}")
print()

# 单个文本的 embedding
single_embedding = huggingface_embedding_high_quality.embed_query("What is Python?")
print(f"✓ 单个查询 embedding 维度: {len(single_embedding)}")
print(f"第一个单词的前5维向量: {single_embedding[:5]}")
print()


