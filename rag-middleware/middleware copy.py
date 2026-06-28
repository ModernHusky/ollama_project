from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import requests
from chromadb import HttpClient
from sentence_transformers import SentenceTransformer
import os

app = FastAPI()

# 根据运行环境选择地址
if os.environ.get("DOCKER_ENV", "false").lower() == "true":
    CHROMA_HOST = "chromadb"
    CHROMA_PORT = 8000
    OLLAMA_URL = "http://ollama:11434"
else:
    CHROMA_HOST = "localhost"
    CHROMA_PORT = 8001
    OLLAMA_URL = "http://localhost:11434"

# 初始化 ChromaDB 客户端
client = HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, ssl=False)
collection = client.get_collection(name="knowledge_base_collection")

# 加载嵌入模型
model_path = "/app/models/bge-large-zh-v1.5" if os.environ.get("DOCKER_ENV", "false").lower() == "true" else os.path.expanduser("~/桌面/my-ollama-project/bge-large-zh-v1.5")
model = SentenceTransformer(model_path)

# 获取模型列表
@app.get("/api/tags")
async def get_models():
    response = requests.get(f"{OLLAMA_URL}/api/tags")
    if response.status_code == 200:
        return response.json()
    else:
        return {"error": f"无法获取模型列表: {response.status_code} - {response.text}"}

# 获取 Ollama 版本（OpenWebUI 需要）
@app.get("/api/version")
async def get_version():
    response = requests.get(f"{OLLAMA_URL}/api/version")
    if response.status_code == 200:
        return response.json()
    else:
        return {"error": f"无法获取版本: {response.status_code} - {response.text}"}

# 生成回答（保留原有端点）
@app.post("/api/generate")
async def generate_with_rag(request: Request):
    data = await request.json()
    query_text = data.get("prompt", "")
    model_name = data.get("model", "deepseek-r1:7b")
    stream = data.get("stream", False)

    # 从 ChromaDB 检索文档
    query_embedding = model.encode([query_text], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents", "distances"]
    )
    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]

    # 构建提示
    prompt = f"用户查询: {query_text}\n\n相关文档:\n"
    for i, (doc, dist) in enumerate(zip(retrieved_docs, distances), 1):
        prompt += f"{i}. {doc} (距离: {dist})\n"
    prompt += "\n请根据以上信息回答用户查询。"

    # 调用 Ollama
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": stream
    }
    ollama_response = requests.post(f"{OLLAMA_URL}/api/generate", json=payload)

    if ollama_response.status_code == 200:
        return ollama_response.json()
    else:
        return {"error": f"Ollama 请求失败: {ollama_response.status_code} - {ollama_response.text}"}


# 新增支持对话的 /api/chat 端点
@app.post("/api/chat")
async def chat_with_rag(request: Request):
    data = await request.json()
    messages = data.get("messages", [])  # 获取对话历史
    model_name = data.get("model", "deepseek-r1:7b")
    stream = data.get("stream", False)

    # 从消息中提取用户最新查询
    user_query = next((msg["content"] for msg in reversed(messages) if msg["role"] == "user"), "")
    
    # 从 ChromaDB 检索文档
    query_embedding = model.encode([user_query], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents", "distances"]
    )
    retrieved_docs = results["documents"][0]
    distances = results["distances"][0]

    # 构建系统提示，包含检索到的文档
    system_prompt = "你是一个助手，以下是从知识库中检索到的相关信息：\n"
    for i, (doc, dist) in enumerate(zip(retrieved_docs, distances), 1):
        system_prompt += f"{i}. {doc} (距离: {dist})\n"
    system_prompt += "\n请根据这些信息回答用户的问题。"

    # 将系统提示添加到消息列表
    enhanced_messages = [{"role": "system", "content": system_prompt}] + messages

    # 调用 Ollama 的 /api/chat 端点
    payload = {
        "model": model_name,
        "messages": enhanced_messages,
        "stream": stream
    }
    ollama_response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, stream=stream)

    if ollama_response.status_code == 200:
        if stream:
            # 返回流式响应，逐行生成 JSON
            async def stream_response():
                for line in ollama_response.iter_lines():
                    if line:
                        # 确保每行是独立的 JSON 对象，并添加换行符
                        yield line + b"\n"
            return StreamingResponse(stream_response(), media_type="application/x-ndjson")
        else:
            return ollama_response.json()
    else:
        return {"error": f"Ollama 请求失败: {ollama_response.status_code} - {ollama_response.text}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)  # Docker 中使用 5000，本地可改为 5001 测试
