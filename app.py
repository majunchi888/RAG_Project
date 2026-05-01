import streamlit as st           # Web UI 框架（快速做交互界面）
import tempfile                 # 临时文件工具
import base64                   # 用于图片解码
from multimodel_RAG import build_multimodel_rag  # 你自己的RAG构建函数

#stream_answer
def stream_answer(chain, question):
    for chunk in chain.stream(question):
        if "answer" in chunk:
            yield chunk["answer"]

# 设置页面配置
st.set_page_config(page_title="Multimodal RAG Chat")

# 页面标题
st.title("📄 Multi-Modal RAG by Virtual Techbox")

if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

# 文件上传组件（只允许PDF）
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:
    # 如果文件和上次不一样 → 重置所有状态
    if uploaded_file.name != st.session_state.last_uploaded_file:
        st.session_state.clear()  # 清空所有状态
        st.session_state.last_uploaded_file = uploaded_file.name  # 记录新文件名
        st.rerun()  # 刷新页面重新加载

# 如果用户上传了文件
if uploaded_file:

    # ==============================
    # 1️⃣ 保存上传的 PDF 到本地临时文件
    # ==============================
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())   # 写入文件内容
        pdf_path = tmp.name              # 获取临时文件路径

    # ==============================
    # 2️⃣ 初始化 session_state（全局状态）
    # ==============================

    # 存 RAG chain（只初始化一次）
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    # 存聊天记录
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ==============================
    # 3️⃣ 构建 RAG（只做一次！）
    # ==============================
    if st.session_state.rag_chain is None:
        with st.spinner("Processing PDF..."):  # 显示加载动画
            # 调用你的函数：解析PDF + 建索引 + 构建RAG链
            st.session_state.rag_chain = build_multimodel_rag(pdf_path)

        st.success("PDF processed successfully!")

    # ==============================
    # 4️⃣ 显示历史聊天记录
    # ==============================
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):   # role = user / assistant
            st.write(msg["content"])         # 显示文本

            # 如果有图片（RAG检索出来的）
            if msg.get("images"):
                st.write("### Retrieved Images")
                for img_b64 in msg["images"]:
                    try:
                        # base64 → 二进制图片
                        image_bytes = base64.b64decode(img_b64)
                        st.image(image_bytes)  # 显示图片
                    except Exception:
                        st.warning("Could not render image")

    # ==============================
    # 5️⃣ 用户输入框（聊天）
    # ==============================
    user_question = st.chat_input("Ask a question")

    # 如果用户输入了问题
    if user_question:

        # ---- 保存用户消息 ----
        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        # 立刻在界面显示用户问题
        st.chat_message("user").write(user_question)

        # ==============================
        # 6️⃣ 调用 RAG 进行推理
        # ==============================
        # response = st.session_state.rag_chain.stream(user_question)

        # # 从返回结果中取字段
        # answer = response.get("answer", "")  # LLM回答

        # # context 里可能包含图片（多模态RAG）
        # images = response.get("context", {}).get("images", [])

        # # ==============================
        # # 7️⃣ 保存 assistant 回复
        # # ==============================
        # st.session_state.messages.append({
        #     "role": "assistant",
        #     "content": answer,
        #     "images": images
        # })

        # 先拿一次完整结果（为了拿 images）
        with st.spinner("正在思考..."):
           response = st.session_state.rag_chain.invoke(user_question)
           images = response.get("context", {}).get("images", [])
        
        # 流式输出 answer
        with st.chat_message("assistant"):
            full_text = st.write_stream(
                stream_answer(st.session_state.rag_chain, user_question)
            )
        
        # 存入历史
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_text,
            "images": images
        })


        # 显示文本回答
        # st.chat_message("assistant").write(answer)
        #streaming输出
       
        # ==============================
        # 8️⃣ 显示检索到的图片
        # ==============================
        if images:
            st.write("### Retrieved Images")
            for img_b64 in images:
                try:
                    image_bytes = base64.b64decode(img_b64)
                    st.image(image_bytes)
                except Exception:
                    st.warning("Could not render image")
# ✅ 修复点3：无文件时清空状态
# ==============================
else:
    # 清空所有记录
    st.session_state.clear()
# build_multimodal_rag(pdf_path)

# 👉 做的事一般包括：

# PDF解析（文本 + 图片）
# embedding
# 建立向量库（FAISS）
# 构建 rag_chain          