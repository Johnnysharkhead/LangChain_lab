#!/usr/bin/env python3
"""
最简单快速的方式使用本地 Granite 模型进行对话问答
granite-4.0-h-350m 是一个 Instruct/Chat 模型，基于 foundation model（Granite-4.0-H-350M-Base）微调得到
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型和分词器（只需加载一次，之后可以重复使用）
print("正在加载模型...")
device = "cpu"  # 如果有 GPU，改为 "cuda"
model_path = "./granite-4.0-h-350m"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
model.to(device)
model.eval()

print("✓ 模型加载完成！\n")

# ========== 最简单的使用方式 ==========
def ask(question):
    """问一个问题，获取答案"""
    # 1. 格式化输入（使用聊天模板）
    chat = [{"role": "user", "content": question}] # 用户问题
    formatted_chat = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) # 格式化输入
    
    # 2. Tokenize
    inputs = tokenizer(formatted_chat, return_tensors="pt").to(device) # 将输入转换为模型可以理解的格式
    input_length = inputs['input_ids'].shape[1] # 输入长度
    
    # 3. 生成回答
    with torch.no_grad(): # 禁用梯度计算，节省内存和计算资源
        outputs = model.generate( # 生成回答
            **inputs, # 输入
            max_new_tokens=200,  # 最大生成长度
            do_sample=True, # 启用采样
            temperature=0.1, # 控制随机性
            pad_token_id=tokenizer.eos_token_id # 设置pad token
        )
    
    # 4. 解码并提取答案
    generated_ids = outputs[0][input_length:] # 只取新生成的部分
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True) # 解码为文本
    print(f"Answer: {answer}")
    return answer.strip()

# ========== 使用示例 ==========
if __name__ == "__main__":
    # 示例1：简单问答
    print("Q: What is the capital of France?")
    print(f"A: {ask('What is the capital of France?')}\n")
    
    # 示例2：继续对话
    print("Q: 请用一句话解释什么是人工智能？")
    print(f"A: {ask('请用一句话解释什么是人工智能？')}\n")


