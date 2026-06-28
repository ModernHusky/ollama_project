from sentence_transformers import SentenceTransformer
import os

model_path = os.path.expanduser("~/桌面/my-ollama-project/bge-large-zh-v1.5")
print(f"加载路径{model_path}")
model = SentenceTransformer(model_path)
embedding = model.encode(["测试用测试用"])
print(f"嵌入维度：{len(embedding[0])}")
print("加载成功")
