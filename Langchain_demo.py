from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 准备工作：初始化大语言模型（Hugging Face Inference API）
# 请确保您已设置好 HUGGINGFACEHUB_API_TOKEN 环境变量
# 可替换为你有权限访问的模型，如 "mistralai/Mistral-7B-Instruct-v0.2" 等

# 从环境变量获取token，如果没有设置会抛出错误
HUGGINGFACEHUB_API_TOKEN = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if not HUGGINGFACEHUB_API_TOKEN:
    raise ValueError("请设置 HUGGINGFACEHUB_API_TOKEN 环境变量")

endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=256,
    temperature=0.0,
    huggingfacehub_api_token=HUGGINGFACEHUB_API_TOKEN,
)
llm = ChatHuggingFace(llm=endpoint)

# --- 知识点应用 ---

# 1. 定义两个不同的“提示模板”（使用花括号 {} 变量）
prompt_summary = ChatPromptTemplate.from_template(
    "请用一句话高度概括 '{topic}' 这个技术概念。"
)

prompt_keywords = ChatPromptTemplate.from_template(
    "请列出 '{topic}' 这个技术领域的三个核心关键词，并用逗号分隔。"
)

# 2. 构建两个独立的、顺序执行的链（RunnableSequence）
#    这里使用了“管道操作符 |”，将提示、模型和输出解析器连接起来
summary_chain = prompt_summary | llm | StrOutputParser() # 摘要链
keywords_chain = prompt_keywords | llm | StrOutputParser() # 关键词链

# 3. 使用 RunnableParallel 实现并行处理
#    这就像一个分叉器，将相同的 'topic' 输入同时发给两个子链
parallel_chains = RunnableParallel(
    summary=summary_chain,
    keywords=keywords_chain,
)

# 4. 构建完整的工作流
#    - RunnablePassthrough.assign() 用于添加新的键值对到输入中
chain = (
        # RunnablePassthrough 会把输入原样透传，同时通过 assign 计算并“增加”一个新键。
        # 这里新键是 generation_result，它的值由 parallel_chains 计算。
        # parallel_chains 会并行调用你之前定义的两条子链：
          # summary_chain 生成摘要文本。
          # keywords_chain 生成关键词文本。

    RunnablePassthrough.assign(
        # 将原始输入中的 'topic' 传递给并行处理模块
        generation_result=parallel_chains
    )
    # 执行后，数据从形如 {"topic": "..."}
    # 变为 {"topic": "...", "generation_result": {"summary": "...", "keywords": "..."}}。
    
    # 通过“管道”把上一步的字典交给一个 lambda 函数。
    # 该 lambda 使用 f-string 格式化最终输出，读取：
    # 原始 x['topic']
    # 并行结果中的 x['generation_result']['summary']
    # 并行结果中的 x['generation_result']['keywords']
    # 返回一段整齐的多行字符串，供后续 invoke(...) 直接打印。
    | (lambda x: f"主题: {x['topic']}\n摘要: {x['generation_result']['summary']}\n关键词: {x['generation_result']['keywords']}")
)



# --- 执行工作流 ---
input_topic = "沃尔沃V90cc"
final_result = chain.invoke({"topic": input_topic})

print(final_result)





template = """Tell me a {adjective} joke about {content}.
"""
prompt = PromptTemplate.from_template(template)

from langchain_core.runnables import RunnableLambda
# Define a function to ensure proper formatting
def format_prompt(variables):
    return prompt.format(**variables)

joke_chain = (
    RunnableLambda(format_prompt)
    | llm
    | StrOutputParser()
)

response = joke_chain.invoke({"adjective": "funny", "content": "chickens"})
print(response)



content = """
    The solar system consists of the Sun, eight planets, their moons, dwarf planets, and smaller objects like asteroids and comets. 
    The inner planets—Mercury, Venus, Earth, and Mars—are rocky and solid. 
    The outer planets—Jupiter, Saturn, Uranus, and Neptune—are much larger and gaseous.
"""

question = "Which planets in the solar system are rocky and solid?"

template = """
    Answer the {question} based on the {content}.
    Respond "Unsure about answer" if not sure about the answer.
    
    Answer:
    
"""
prompt = PromptTemplate.from_template(template)

# Create the LCEL chain
qa_chain = (
    RunnableLambda(format_prompt)
    | llm 
    | StrOutputParser()
)

# Run the chain
answer = qa_chain.invoke({"question": question, "content": content})
print(answer)






# TODO: Create your prompt template
template_movie_review = """

Analyze the following product review:
"{true_review}"

Provide your analysis in the following format:
- Sentiment: (positive, negative, or neutral)
- Key Features Mentioned: (list the product features mentioned)
- Summary: (brief summary of the review)

"""

prompt_movie_review = PromptTemplate.from_template(template_movie_review)

# TODO: Create a formatting function
def format_review_prompt(variables):
    return prompt_movie_review.format(**variables)

# TODO: Build your LCEL chain
# Create the LCEL chain
test_chain = (
    RunnableLambda(format_review_prompt)
    | llm 
    | StrOutputParser()
)

# Example reviews to process
reviews = [
    "I love this smartphone! The camera quality is exceptional and the battery lasts all day. The only downside is that it heats up a bit during gaming.",
    "This laptop is terrible. It's slow, crashes frequently, and the keyboard stopped working after just two months. Customer service was unhelpful."
]

# TODO: Process the reviews
index = 0
for review in reviews:
    print(f"==== Review #{index+1} ====")
    print(review)
    print("================================================")
    response = test_chain.invoke({"true_review": review})
    print(response)
    index += 1
    