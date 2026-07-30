# AI Deep Research Assistant

一个基于 **LangGraph** 和 **MCP (Model Context Protocol)** 构建的深度研究助手。该项目能够根据用户输入的研究主题，自动拆解任务、执行全网搜索、记录研究笔记并最终生成结构化的深度研究报告。

## 🌟 核心特性

- **多 Agent 协作**: 使用 LangGraph 编排研究规划者（Planner）、研究执行者（Researcher）和报告撰写者（Reporter）。
- **任务驱动流**: 自动将复杂主题拆解为多个互补的子任务，并行执行。
- **原生 MCP 支持**: 通过 Model Context Protocol 协议实现工具调用，支持笔记持久化管理和多样化搜索。
- **实时流式输出**: 支持 SSE (Server-Sent Events)，实时展示 Agent 的思考过程、工具调用状态和研究摘要。
- **灵活的模型支持**: 兼容 OpenAI 格式 API，支持 Ollama、LM Studio 等本地大模型。
- **现代前端界面**: 使用 Vue 3 + Vite 构建，提供极佳的交互体验。

## 🛠️ 技术栈

### 后端 (Backend)
- **核心框架**: Python 3.10+, FastAPI
- **Agent 框架**: LangGraph, LangChain
- **协议**: Model Context Protocol (MCP)
- **依赖管理**: uv

### 前端 (Frontend)
- **框架**: Vue 3 (Composition API)
- **构建工具**: Vite
- **语言**: TypeScript
- **样式**: Tailwind CSS (或自定义 CSS)

## 🚀 快速开始

### 1. 克隆项目
```bash
git clone https://github.com/li282886931/ai_deepresearch.git
cd ai_deepresearch
```

### 2. 后端配置
```bash
cd backend
# 复制并配置环境变量
cp .env.example .env
# 安装依赖 (推荐使用 uv)
uv sync
```
在 `.env` 中配置你的 LLM API Key (如 OpenAI, Ollama) 和搜索 API (Tavily)。

### 3. 前端配置
```bash
cd frontend
npm install
```

### 4. 运行项目
- **启动后端**: `uv run src/main.py`
- **启动前端**: `npm run dev`

访问 `http://localhost:5173` 即可开始你的深度研究。

## 📁 项目结构

```text
├── backend/
│   ├── src/
│   │   ├── agent.py          # 核心编排逻辑
│   │   ├── graph.py          # LangGraph 状态机定义
│   │   ├── mcp_server.py     # 原生 MCP 工具服务端
│   │   ├── services/         # 规划、总结、搜索等服务
│   │   └── main.py           # FastAPI 入口
│   └── pyproject.toml        # 依赖配置
├── frontend/
│   ├── src/
│   │   ├── App.vue           # 主界面
│   │   └── services/api.ts   # API 交互
│   └── package.json
└── notes/                    # 研究笔记存储目录 (本地)
```

## 🤝 贡献

欢迎提交 Issue 或 Pull Request 来改进项目。

## 📄 开源协议

MIT License
