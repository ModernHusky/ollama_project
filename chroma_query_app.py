import os
import streamlit as st
from chromadb import HttpClient
from sentence_transformers import SentenceTransformer

# 初始化 ChromaDB 客户端
client = HttpClient(host="localhost", port=8001, ssl=False) 
collection = client.get_collection(name="knowledge_base_collection")

# 加载嵌入模型
@st.cache_resource
def load_model():
    model_path = os.path.expanduser("~/桌面/my-ollama-project/bge-large-zh-v1.5")
    try:
        return SentenceTransformer(model_path)
    except Exception as e:
        st.error(f"模型加载失败:{e}")
        raise
        
# Streamlit 界面
st.title("ChromaDB 查询工具")
with st.spinner("Pulling BGE..."):
    model = load_model()
st.success("Done!")
    
st.write("输入查询文本，查找 knowledge_base_collection 中的相关文档")
query_text = st.text_input("请输入查询内容", "输入一个查询示例")

if st.button("查询"):
    # 生成查询嵌入
    query_embedding = model.encode([query_text], normalize_embeddings=True).tolist()
    
    # 执行查询
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3,
        include=["documents","distances"]
    )
    
    # 显示结果
    st.subheader("查询结果")
    for i in range(len(results["ids"][0])):
        st.write(f"**ID**: {results['ids'][0][i]}")
        st.write(f"**文档内容**: {results['documents'][0][i]}")
        st.write(f"**相似度距离**: {results['distances'][0][i]}")
        st.write("---")

# 显示集合统计信息
if st.button("查看集合统计"):
    count = collection.count()
    st.write(f"集合 'knowledge_base_collection' 中的文档数量: {count}")
