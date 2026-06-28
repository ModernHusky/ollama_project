import os
import time
from chromadb import HttpClient
from sentence_transformers import SentenceTransformer

# 记录时间戳的辅助函数
def log_step(step_name):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 开始 {step_name}...")

# 初始化 ChromaDB HTTP 客户端
log_step("初始化 ChromaDB 客户端")
try:
    client = HttpClient(host="localhost", port=8001)
    print("成功连接到 ChromaDB 服务")
except Exception as e:
    print(f"连接 ChromaDB 失败: {e}")
    exit()
    
# 创建或获取一个集合
log_step("创建或获取集合")
collection_name = "knowledge_base_collection"
try:
    collection = client.get_collection(name=collection_name)
    print(f"集合 '{collection_name}' 已存在")
except:
    collection = client.create_collection(name=collection_name)
    print(f"创建新集合 '{collection_name}'")

# 加载 bge-large-zh-v1.5 模型
log_step("加载 bge-large-zh-v1.5 模型")
model_path = os.path.expanduser("~/桌面/my-ollama-project/bge-large-zh-v1.5")
model = SentenceTransformer(model_path)
print("模型加载完成")

# 知识库文件夹路径
knowledge_base_dir = "knowledge_base"

# 读取所有 txt 文件
log_step("读取知识库文件")
documents = []
ids = []
for filename in os.listdir(knowledge_base_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(knowledge_base_dir, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:  # 确保文件不为空
                documents.append(content)
                ids.append(filename)
print(f"读取到 {len(documents)} 个文档")

if not documents:
    print("知识库文件夹中没有有效的 txt 文件！")
    exit()

# 生成嵌入向量
log_step("生成嵌入向量")
embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=True)
print("嵌入向量生成完成")

# 将文档和嵌入向量存储到 ChromaDB
log_step("存储数据到 ChromaDB")
try:
    collection.add(
        documents=documents,
        embeddings=embeddings.tolist(),
        ids=ids
    )
    print(f"已成功将 {len(documents)} 个文档存储到 ChromaDB 集合 '{collection_name}' 中！")
except Exception as e:
    print(f"存储文档失败: {e}")
    exit()


