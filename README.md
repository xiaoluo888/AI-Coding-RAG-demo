# RAG Agent Demo

一个适合本地运行和录制 demo 的知识库问答项目，使用：

- Streamlit 构建页面
- LangChain 负责文档处理与模型调用
- LangGraph 显式组织 `retrieve -> generate -> format_output` 工作流
- Chroma 作为持久化向量数据库

这个项目适合做 Agent / RAG demo 的原因很简单：流程短、结构清楚、可视化明显，既能展示文档入库，也能展示 LangGraph 如何把检索和生成组织成一个清晰可讲的执行链路。

## 项目结构

```text
AI-Coding-RAG-demo/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .env.example
├── data/
│   ├── uploads/
│   └── vectordb/
├── core/
│   ├── __init__.py
│   ├── loader.py
│   ├── splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_chain.py
│   ├── graph.py
│   └── schemas.py
└── utils/
    ├── __init__.py
    ├── file_utils.py
    └── text_utils.py
```

## 功能说明

- 支持上传多个 PDF / TXT / MD 文件
- 文档会保存到本地 `data/uploads/`
- 自动执行文本清洗、切分、向量化并写入 Chroma
- 向量库持久化在 `data/vectordb/`，重启后可继续使用
- 问答时展示最终回答、命中的来源片段和来源文件名
- 使用 LangGraph 显式定义 RAG 工作流

## 环境要求

- Python 3.11
- Windows / Linux / macOS 均可运行

## 安装步骤

1. 进入项目目录：

```bash
cd AI-Coding-RAG-demo
```

2. 安装依赖：

```bash
pip install -r requirements.txt
```

3. 配置环境变量：

```bash
cp .env.example .env
```

Windows PowerShell 可使用：

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`，填写你的 DashScope / Tongyi 参数。

## 环境变量说明

`.env.example` 中包含以下配置项：

```env
DASHSCOPE_API_KEY=
CHAT_MODEL=
EMBEDDING_MODEL=
```

说明：

- `DASHSCOPE_API_KEY`：DashScope 的 API Key
- `CHAT_MODEL`：聊天模型名称
- `EMBEDDING_MODEL`：向量模型名称

## 启动方式

```bash
streamlit run app.py
```

启动后浏览器会打开本地页面，你可以：

1. 上传文档
2. 点击“开始入库”
3. 查看知识库状态
4. 输入问题并发起问答
5. 查看回答与来源片段

## 代码结构说明

- `app.py`
  Streamlit 页面入口，负责上传、入库、问答和结果展示。

- `config.py`
  统一管理目录、模型、切分参数、检索参数等配置。

- `core/loader.py`
  负责解析 PDF / TXT / MD 文档，并补充基础 metadata。

- `core/splitter.py`
  使用 `RecursiveCharacterTextSplitter` 进行文本切分。

- `core/embeddings.py`
  初始化 DashScope Embedding 模型。

- `core/vector_store.py`
  负责 Chroma 初始化、写入、检索和统计信息查询。

- `core/rag_chain.py`
  负责 Prompt 模板和基于检索上下文的答案生成。

- `core/graph.py`
  使用 LangGraph 组织 `retrieve -> generate -> format_output` 三节点流程。

- `core/schemas.py`
  定义图状态结构，方便讲解工作流输入输出。

- `utils/file_utils.py`
  负责上传文件保存和文件类型检查。

- `utils/text_utils.py`
  负责文本清洗，减少无效空白和杂乱换行。

## 运行步骤

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 常见问题排查

### 1. 页面能打开，但入库时报错 API Key 缺失

检查 `.env` 是否已创建，并确认以下变量已正确填写：

```env
DASHSCOPE_API_KEY=your_key
CHAT_MODEL=your_chat_model
EMBEDDING_MODEL=your_embedding_model
```

### 2. PDF 无法解析或内容为空

- 请确认 PDF 不是纯扫描件
- 当前方案使用 `pypdf`，适合文本型 PDF
- 如果是扫描版 PDF，可后续扩展 OCR，但本 demo 默认不引入复杂依赖

### 3. 问答结果不理想

- 可尝试调大 `config.py` 中的 `retrieval_top_k`
- 可调整 `chunk_size` 和 `chunk_overlap`
- 可更换更强的 Chat Model 或 Embedding Model

### 4. 知识库已存在，但页面统计为空

- 请确认 `data/vectordb/` 目录没有被清空
- 请确认 `config.py` 中 `chroma_collection_name` 未被改动

### 5. Windows 下复制 `.env.example` 失败

请使用 PowerShell：

```powershell
Copy-Item .env.example .env
```

### 6. 首次安装依赖较慢

这是正常现象，`chromadb`、`langchain` 相关依赖较多。建议使用稳定网络或项目虚拟环境。
