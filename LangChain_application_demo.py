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


# Hugging Face Hub 上的模型 
# ↓
# HuggingFaceEndpoint (配置端点信息)
# ↓
# ChatHuggingFace (包装成 ChatModel)
# ↓
# llm.invoke() (调用模型)

# test this chat model
# ChatModel 返回的是 AIMessage 对象，使用 .content 属性只获取回答内容
test_response = llm.invoke("What is the capital of France?")
print(test_response.content)


from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
# SystemMessage: Use this message type to prime AI behavior. This message type is usually passed in as the first in a sequence of input messages.
# HumanMessage: This message type represents a message from a person interacting with the chat model.
# AIMessage: This message type, which can be either text or a request to invoke a tool, represents a message from the chat model.
msg = llm.invoke(
    [
        SystemMessage(content="You are a helpful AI bot that assists a user in choosing the perfect book to read in one short sentence"),
        HumanMessage(content="I enjoy mystery novels, what should I read?")
    ]
)
print(msg.type) # AIMessage
print(msg.content)  


from langchain_core.prompts import PromptTemplate

# create a prompt template
prompt = PromptTemplate.from_template("Tell me one {adjective} joke about {topic}") 
# We also create a dictionary to store inputs that will replace the placeholders. 
input_ = {"adjective": "funny", "topic": "cats"} 
# Finally, format the prompt template with the input dictionary. T
prompt.invoke(input_) 


"""
Chat prompt templates
"""
# Import the ChatPromptTemplate class from langchain_core.prompts module
from langchain_core.prompts import ChatPromptTemplate

# Create a ChatPromptTemplate with a list of message tuples
# Each tuple contains a role ("system" or "user") and the message content
# The system message sets the behavior of the assistant
# The user message includes a variable placeholder {topic} that will be replaced later
prompt = ChatPromptTemplate.from_messages([
 ("system", "You are a helpful assistant"),
 ("user", "Tell me a joke about {topic}")
])

# Create a dictionary with the variable to be inserted into the template
# The key "topic" matches the placeholder name in the user message
input_ = {"topic": "cats"}

# Format the chat template with our input values
# This replaces {topic} with "cats" in the user message
# The result will be a formatted chat message structure ready to be sent to a model
print(prompt.invoke(input_),"\n\n")



"""
MessagesPlaceholder
"""
# Import MessagesPlaceholder for including multiple messages in a template
from langchain_core.prompts import MessagesPlaceholder
# Import HumanMessage for creating message objects with specific roles
from langchain_core.messages import HumanMessage

# Create a ChatPromptTemplate with a system message and a placeholder for multiple messages
# The system message sets the behavior for the assistant
# MessagesPlaceholder allows for inserting multiple messages at once into the template
prompt = ChatPromptTemplate.from_messages([
("system", "You are a helpful and honest assistant"),
MessagesPlaceholder("msgs")  # This will be replaced with one or more messages
])

# Create an input dictionary where the key matches the MessagesPlaceholder name
# The value is a list of message objects that will replace the placeholder
# Here we're adding a single HumanMessage asking about the day after Tuesday
input_ = {"msgs": [HumanMessage(content="What is the day after Tuesday?"),
        HumanMessage(content="What color is the sky?"),
        HumanMessage(content="2 + 3 = ?")
        ]}

# Format the chat template with our input dictionary
# This replaces the MessagesPlaceholder with the HumanMessage in our input
# The result will be a formatted chat structure with a system message and our human message
messages = prompt.invoke(input_)
print(messages, "\n\n")

# ========== 关于 additional_kwargs 和 response_metadata 的说明 ==========
# 
# LangChain 的消息对象（SystemMessage, HumanMessage, AIMessage）都有以下属性：
#
# 1. additional_kwargs: {} 
#    - 用于存储模型特定的额外参数（例如 OpenAI 的 function_call, tool_calls 等）
#    - 通常为空字典 {}，但在某些高级场景下会包含特定模型的额外信息
#    - 示例：OpenAI 的工具调用信息会存储在这里
#
# 2. response_metadata: {}
#    - 用于存储模型响应的元数据（例如 token 使用量、模型名称、finish_reason 等）
#    - 对于 AIMessage，这里可能包含：
#      * token_usage: {'input_tokens': 10, 'output_tokens': 20, 'total_tokens': 30}
#      * model_name: 'meta-llama/Meta-Llama-3.1-8B-Instruct'
#      * finish_reason: 'stop'
#      * 等其他模型返回的元数据
#    - 对于输入消息（HumanMessage, SystemMessage），通常为空 {}
#
# 这些字段是 LangChain 消息对象的标准属性，用于保持兼容性和存储额外信息
# 在大多数情况下，我们主要关注消息的 content 属性来获取实际内容

chain = prompt | llm  # it means the output of the prompt is the input of the llm
response = chain.invoke(input = input_) # invoke the chain, input_ is the original input of the chain
print(response.content, "\n\n")






"""
Output parsers

Output parsers take the output from an LLM and transform that output to a more suitable format. 
Parsing the output is very useful when you are using LLMs to generate any form of structured data, or to normalize output from chat models and other LLMs.
"""

# ========== 第一部分：导入必要的模块 ==========
# Import the JsonOutputParser from langchain_core to convert LLM responses into structured JSON
from langchain_core.output_parsers import JsonOutputParser
# Import BaseModel and Field from pydantic directly
# - BaseModel: Pydantic 的基础模型类，用于定义数据模型
# - Field: 用于定义字段的元数据（如描述、验证规则等）
from pydantic import BaseModel, Field

# ========== 第二部分：定义数据结构（使用 Pydantic 模型） ==========
# Define your desired data structure.
# define a Pydantic model for the joke
# 后面 JsonOutputParser 会用 Pydantic 模型生成 JSON Schema，然后将 Schema 转换为格式指令插入到 prompt 中，指导 LLM 输出符合该结构的 JSON


# Pydantic 模型的作用：
# 1. 定义期望的数据结构（字段名称和类型），Pydantic 自动生成 JSON Schema
# 2. 提供数据验证（确保类型正确），专注于数据验证和序列化
# 3. 生成 JSON Schema（用于告诉 LLM 如何格式化输出）
class Joke(BaseModel): 
    setup: str = Field(description="question to set up a joke")      # setup 字段：笑话的问题部分
    punchline: str = Field(description="answer to resolve the joke")  # punchline 字段：笑话的答案部分
    
    # 这个模型定义了一个笑话应该有两个字符串字段：
    # - setup: 设置问题/情景
    # - punchline: 笑点/答案
    # 示例 JSON: {"setup": "Why did the chicken cross the road?", "punchline": "To get to the other side!"}


# ========== 第三部分：设置查询和输出解析器 ==========
# And a query intended to prompt a language model to populate the data structure.
joke_query = """Tell me a joke"""

# Set up a parser + inject instructions into the prompt template.
# JsonOutputParser: 将 LLM 的文本输出解析为 JSON 格式
# pydantic_object=Joke: 指定期望的数据结构（根据 Joke 模型生成 JSON Schema）
output_parser = JsonOutputParser(pydantic_object=Joke)

# Get the formatting instructions for the output parser
# This generates guidance text that tells the LLM how to format its response
# 
# get_format_instructions() 会生成类似这样的指令：
# "输出必须是符合以下 JSON Schema 的 JSON 对象：
#  {
#    'setup': 'string',    # 笑话的问题部分
#    'punchline': 'string'  # 笑话的答案部分
#  }"
# 
# 这些指令会被插入到 prompt 中，告诉 LLM 如何格式化它的回答
format_instructions = output_parser.get_format_instructions() # get the format instructions from the output parser

# ========== 第四部分：创建包含格式指令的 Prompt 模板 ==========
# Create a prompt template that includes:
# 1. Instructions for the LLM to answer the user's query
# 2. Format instructions to ensure the LLM returns properly structured data
# 3. The actual user query placeholder
prompt = PromptTemplate(
    template="Answer the user query.\n{format_instructions}\n{query}\n",
    # template 说明：
    # - "Answer the user query." - 告诉 LLM 要回答用户的问题
    # - {format_instructions} - 格式化指令占位符（会被替换为实际的 JSON Schema 指令）
    # - {query} - 用户查询占位符
    # eg: Answer the user query. {"setup": "string", "punchline": "string"}  Tell me a joke.
    
    # 动态变量：每次调用时需要提供的变量
    input_variables=["query_input"], 
    # input_variables 中的变量需要在调用时通过 invoke() 提供
    
    # 静态变量：创建 prompt 时就设置好的变量
    partial_variables={"format_instructions": format_instructions}, 
    # partial_variables 中的变量在创建 prompt 时就已经填充，不需要在调用时提供
)

# ========== 第五部分：创建处理链（Chain） ==========
# Create a processing chain that:
# 1. Formats the prompt using the template
# 2. Sends the formatted prompt to the Llama LLM
# 3. Parses the LLM's response using the output parser to extract structured data
chain = prompt | llm | output_parser

# 链式操作说明（使用管道符 | 连接）：
# prompt -> llm -> output_parser
# 
# 执行流程：
# 1. prompt: 接收 {"query": "Tell me a joke."}
#    输出：格式化的完整 prompt 字符串
#    例如："Answer the user query.\n[格式指令]...\nTell me a joke.\n"
#
# 2. llm: 接收格式化后的 prompt
#    输出：AIMessage 对象，包含 LLM 生成的原始文本响应
#    例如：AIMessage(content='{"setup": "Why...", "punchline": "..."}')
#
# 3. output_parser: 接收 AIMessage 对象
#    输出：解析后的结构化数据（字典或 Pydantic 对象）
#    例如：{'setup': 'Why...', 'punchline': '...'}

# ========== 第六部分：调用链并获取结构化结果 ==========
# Invoke the chain with a specific query about jokes
# This will:
# 1. Format the prompt with the joke query
# 2. Send it to Llama
# 3. Parse the response into the structure defined by your output parser
# 4. Return the structured result
response = chain.invoke({"query": joke_query})

# response 的类型和内容：
# - 类型：dict（字典）
# - 内容：根据 Joke 模型解析出的结构化数据
#   例如：{"setup": "Why did the chicken cross the road?", "punchline": "To get to the other side!"}
#
# 优势：
# 1. 结构化：不再是纯文本，而是结构化的字典数据
# 2. 类型安全：可以直接访问 response["setup"] 和 response["punchline"]
# 3. 易于处理：可以直接转换为 JSON、存储到数据库等
print(type(prompt), "\n\n")

print("=== Output Parser 结果 ===")
print(f"响应内容: {response}")
print(f"响应类型: {type(response)}")
print(f"可以直接访问字段: setup = '{response.get('setup', 'N/A')}'")
print(f"               punchline = '{response.get('punchline', 'N/A')}'")
print("\n")





# ========== 输出格式详解：什么是输出格式，在哪里约束？ ==========
from langchain_core.output_parsers import CommaSeparatedListOutputParser

# ========== 第一部分：定义输出格式约束 ==========
# Create an instance of the parser that will convert comma-separated text into a Python list
output_parser = CommaSeparatedListOutputParser()

# Get formatting instructions that will tell the LLM how to structure its response
# These instructions explain to the LLM that it should return items in a comma-separated format
# 
# format_instructions 的内容（这是格式约束的核心）：
# "Your response should be a list of comma separated values, eg: `foo, bar, baz` or `foo,bar,baz`"
#
# 这个指令定义了输出格式：
# - 格式：逗号分隔的值（comma-separated values）
# - 示例：'item1, item2, item3' 或 'item1,item2,item3'
# - 目标：让 LLM 知道应该返回这种格式的文本
format_instructions = output_parser.get_format_instructions()

# ========== 第二部分：将格式约束插入到 Prompt 中 ==========
# Create a prompt template that:
# 1. Instructs the LLM to answer the user query
# 2. Includes format instructions so the LLM knows to respond with comma-separated values
# 3. Asks the LLM to list five items of the specified subject
prompt = PromptTemplate(
    template="Answer the user query. {format_instructions}\nList five {subject}.",
    # 注意：{format_instructions} 在这里是关键！
    # 这个占位符会被替换为实际的格式指令，告诉 LLM 如何格式化输出
    #
    # 最终的 prompt 会变成类似这样：
    # "Answer the user query. 
    #  Your response should be a list of comma separated values, eg: `foo, bar, baz` or `foo,bar,baz`
    #  List five ice cream flavors."
    
    input_variables=["subject"],  # This variable will be provided when the chain is invoked
    partial_variables={"format_instructions": format_instructions},  # This variable is set once when creating the prompt
    # partial_variables 在这里的作用：
    # - 将 format_instructions 插入到 template 中的 {format_instructions} 位置
    # - 这样 LLM 就能看到格式要求，知道应该输出逗号分隔的值
)

# ========== 第三部分：创建处理链 ==========

chain = prompt | llm | output_parser

# ========== 第四部分：执行并解析 ==========
# Invoke the processing chain with "ice cream flavors" as the subject
# This will:
# 1. Substitute "ice cream flavors" into the prompt template
# 2. Send the formatted prompt to the Llama LLM
# 3. Parse the LLM's comma-separated response into a Python list
response = chain.invoke({"subject": "ice cream flavors"})

print("=== 输出格式转换结果 ===")
print(f"响应内容: {response}")
print(f"响应类型: {type(response)}")
print(f"响应长度: {len(response)} 个元素")