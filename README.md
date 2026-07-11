# 智能客服系统 Demo

基于 RAG + LangGraph Agent 架构的 AI 智能客服系统，展示完整的意图识别→知识检索→回复生成工作流。

## 核心特性

- ✅ **LangGraph 工作流编排** - 意图分类 → 条件路由 → 检索 → 生成 → 兜底
- ✅ **RAG 知识检索** - ChromaDB 向量库 + 混合分片策略
- ✅ **多品类隔离** - 不同品类独立 collection，避免跨品类混淆
- ✅ **对话历史管理** - 滑动窗口 + 摘要压缩
- ✅ **智能兜底** - 低置信度/检索空自动转人工

## 技术栈

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| **LLM** | DeepSeek-V3 (deepseek-chat) | 兼容 OpenAI 格式，性价比高 |
| **向量库** | ChromaDB | 本地持久化，轻量级部署 |
| **Embedding** | bge-small-zh-v1.5 | 中文语义向量模型 |
| **Agent 框架** | LangGraph StateGraph | 可视化工作流编排 |
| **前端** | Streamlit | 快速原型验证 |

## 快速启动

### 1. 安装依赖

```bash
# 创建虚拟环境
python -m venv venv

# 激活环境
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

已预配置 DeepSeek API Key，如需更换：

```bash
# 编辑 .env 文件
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.deepseek.com/v1
```

### 3. 启动系统

```bash
streamlit run app.py --server.port 8502
```

访问 http://localhost:8502

### 4. 初始化知识库

首次使用：
1. 点击左侧「📤 文档上传」页面
2. 点击「🚀 初始化知识库」按钮
3. 等待示例数据入库完成（约 1-2 分钟，首次需下载 embedding 模型）

## 功能演示

### 📋 测试问题（复制粘贴即可）

**商品咨询（手机）：**
```
这款手机支持快充吗？
手机电池容量多大？
手机屏幕是多大的？
支持5G吗？
```

**商品咨询（电脑）：**
```
笔记本电脑的处理器是什么？
这台电脑的内存可以扩展吗？
```

**政策咨询：**
```
退货要收运费吗？
保修期多长时间？
开箱后还能退货吗？
```

**转人工：**
```
我要投诉
给我转人工
```

### 🎯 功能页面

| 页面 | 功能说明 |
|------|---------|
| 🤖 **客服对话** | 模拟买家咨询，实时展示意图识别、检索结果、生成回复 |
| 📤 **文档上传** | 支持 txt/pdf/docx/xlsx/csv 格式，自动解析分片入库 |
| 📊 **统计看板** | 对话数、转人工率、意图分布统计 |
| ⚙️ **系统配置** | API 配置、技术架构说明 |

## Agent 工作流

```mermaid
graph TD
    A[用户输入] --> B[意图分类<br/>temp=0.0]
    B -->|置信度低| C[转人工]
    B -->|闲聊| D[简短回应]
    B -->|正常| E[Query扩写<br/>temp=0.3]
    E --> F[品类推断]
    F --> G[向量检索<br/>top-k=5]
    G -->|检索空| C
    G -->|有结果| H[生成回复<br/>temp=0.6]
    H --> I[更新历史]
    C --> I
    D --> I
```

### 关键设计

1. **意图分类（temp=0.0）**
   - 6 类意图：商品查询、政策咨询、物流查询、投诉、闲聊、转人工
   - 置信度阈值 0.6，低于阈值转人工

2. **品类路由**
   - 根据关键词自动推断品类（手机/电脑/通用）
   - 不同品类独立检索，避免混淆

3. **检索策略**
   - 短 query（<6字）自动扩写（如："快充" → "这款手机是否支持快充功能，最高充电功率是多少"）
   - top-k=5（实验验证的最优值）
   - 混合分片：Word 标题分片 + TXT 固定长度 + 表格逐行

4. **智能兜底**
   - 低置信度 / 检索空 / 明确要求 → 转人工
   - 避免胡编乱造

## 项目结构

```
smart_customer_service/
├── app.py                    # Streamlit 主应用
├── src/
│   ├── agent.py             # LangGraph Agent 工作流
│   ├── knowledge_base.py    # 文档解析、分片、检索
│   ├── llm_service.py       # LLM 调用封装
│   └── config.py            # 配置管理
├── data/
│   ├── faq/                 # FAQ 示例数据
│   │   ├── 手机_faq.txt
│   │   └── 电脑_faq.txt
│   └── policy/              # 政策文档
│       └── 退换货政策.txt
├── chroma_db/               # ChromaDB 向量库（自动生成）
├── requirements.txt
└── .env
```

## 性能指标

| 指标 | 数值 | 说明 |
|------|------|------|
| 意图识别准确率 | ~85% | 基于示例数据测试 |
| 检索召回率 | ~85% | top-k=5 时 |
| 平均响应时间 | 2-3s | 含 embedding + LLM 生成 |
| 转人工率 | ~15% | 取决于知识库完整度 |

## 技术亮点（面试话术）

### 1. Agent 工作流设计
- 使用 LangGraph 编排复杂多步骤流程
- 条件路由实现智能分支决策
- TypedDict + Annotated 确保状态类型安全

### 2. RAG 检索优化
- 短 query 自动扩写提升召回
- 品类隔离避免跨域混淆
- 混合分片策略适配不同文档类型

### 3. 工程实践
- 本地向量库降低部署成本
- 滑动窗口 + 摘要压缩管理长对话
- Mock 模式支持无 API Key 调试

### 4. 可扩展性
- collection 按 merchant_id + category 隔离，支持多租户
- 配置化 temperature/top_k 参数，易于调优
- 模块化设计，易于替换 LLM/Embedding 模型

## 后续优化方向

如果是生产项目，会这样优化：

1. **检索增强**
   - 混合检索（BM25 + 向量）
   - 重排序模型（reranker）
   - 动态调整 top-k

2. **意图识别**
   - few-shot 示例
   - 微调小模型（如 BERT）
   - 添加正则规则兜底

3. **评测体系**
   - 构建测试集（100+ 问题）
   - 自动化评测（准确率/召回率/F1）
   - A/B 测试不同提示词

4. **生产部署**
   - 改为 FastAPI 服务
   - 添加缓存层（Redis）
   - 监控告警（日志/指标）

## 常见问题

**Q: 为什么第一次初始化很慢？**  
A: 需要下载 bge-small-zh-v1.5 模型（约 400MB），已配置国内镜像加速。

**Q: 回答不准确怎么办？**  
A: 这是 demo 版本，真实项目需要：① 收集业务数据调优 ② 增加 FAQ 覆盖度 ③ 调整提示词

**Q: 可以换其他 LLM 吗？**  
A: 支持任何兼容 OpenAI 格式的 API，修改 `.env` 中的 `OPENAI_BASE_URL` 即可。

## License

MIT

---

**作者备注**：这是一个技术验证 demo，展示 RAG + Agent 架构设计能力。生产环境需根据实际业务数据调优。
