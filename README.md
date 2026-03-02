# LangGraph Learning

A progressive collection of 10 hands-on projects covering core LangGraph and LangChain patterns — from basic agents to multi-agent architectures with FastAPI. Each project builds on the concepts introduced before it, making this a good end-to-end learning path for building production-grade LLM agent systems.

---

## Prerequisites

- Python ≥ 3.10
- An [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service) resource with at least one chat deployment
- A [Tavily](https://tavily.com/) API key (free tier available) for projects that use web search

---

## 1. Create a Virtual Environment

It is strongly recommended to isolate project dependencies in a virtual environment.

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> If you see a PowerShell execution policy error, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

Once the environment is active, your terminal prompt will show `(.venv)`.

---

## 2. Install Dependencies

With the virtual environment active:

```bash
pip install -r requirements.txt
```

This installs all packages needed across all 10 projects, including LangGraph, LangChain, ChromaDB, FastAPI, and Uvicorn.

> All projects use **Azure OpenAI** — not standard OpenAI endpoints. Make sure your Azure resource has the required deployments.

---

## 3. Environment Variables

Create a `.env` file in the repo root. Every project loads this file automatically via `python-dotenv`. Fill in the values from your Azure portal and Tavily dashboard.

```dotenv
# ── Azure OpenAI (Chat) ────────────────────────────────────────────────────────
# Required by all projects that use an LLM
AZURE_OPENAI_API_KEY=your_api_key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=your_chat_deployment_name
AZURE_OPENAI_MODEL_NAME=gpt-4o
AZURE_OPENAI_VERSION=2024-08-01-preview

# ── Azure OpenAI (Embeddings) ──────────────────────────────────────────────────
# Required only for project 8 (RAG Agent)
AZURE_OPENAI_EMBEDDINGS_API_KEY=your_api_key
AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT_NAME=your_embeddings_deployment_name
AZURE_OPENAI_EMBEDDINGS_MODEL_NAME=text-embedding-ada-002

# ── Tavily Search ──────────────────────────────────────────────────────────────
# Required for projects 1, 3, 5, 6, 7, 9, and 10
TAVILY_API_KEY=your_tavily_key
```

---

## Project Details

### 1 — Basic Agent

**Concepts:** Tool use, zero-shot ReAct reasoning, `initialize_agent`, custom `@tool` decorator.

This is the simplest starting point. A LangChain ReAct agent is initialized with two tools: a `TavilySearchResults` tool for live web search and a custom `get_current_date` tool that returns today's date. The agent is given a natural language query and autonomously decides which tools to call and in what order to reach an answer. The example query — *"When did India win the Champions Trophy and how many days ago was that?"* — requires the agent to search for the event date and compute the difference from today's date using the date tool.

**Key files:**
- `main.py` — defines the tools, initializes the agent, and invokes it with the example query

```bash
python 1_Basic_agent/main.py
```

---

### 2 — Reflection Agent

**Concepts:** `MessageGraph`, the Reflection pattern, multi-step LLM pipelines, cyclic graphs with conditional termination.

Introduces the Reflection agentic pattern using LangGraph's `MessageGraph`. Two separate LLM chains are wired into a loop:
1. A **generator** chain that writes a tweet on a given topic.
2. A **reflector** chain that critiques the tweet and suggests improvements.

The graph cycles between these two nodes up to 3 times. On each iteration the generator receives the full message history (including the critique) and improves its output. This demonstrates how to build iterative self-improvement loops without managing state manually.

**Key files:**
- `chains.py` — defines the generator and reflector prompt chains
- `main.py` — constructs the `MessageGraph`, wires the nodes, sets the cycle condition, and runs the graph

```bash
python 2_Reflection_agent/main.py
```

---

### 3 — Reflexion Agent

**Concepts:** Structured output with Pydantic, tool calling, the [Reflexion paper](https://arxiv.org/abs/2303.11366) pattern, multi-step research loops.

A more advanced take on self-improvement. The graph implements the Reflexion paper's approach:
1. An **actor** LLM answers a question using a typed Pydantic schema (`AnswerQuestion`) that includes the answer, a reflection, and a list of search queries to follow up on.
2. The search queries are executed in parallel via Tavily and the results are injected back as `ToolMessage` entries.
3. A **revisor** LLM then rewrites the answer using a `ReviseAnswer` schema that additionally requires inline citations from the search results.

This loop runs for `MAX_ITERATIONS = 2`, after which the final revised answer is printed. It demonstrates how to combine structured LLM output, real-time tool execution, and iterative revision in a single graph.

**Key files:**
- `schema.py` — Pydantic models (`AnswerQuestion`, `ReviseAnswer`)
- `chains.py` — actor and revisor chain definitions with tool binding
- `execute_tools.py` — node that runs Tavily searches from extracted queries
- `main.py` — assembles the `MessageGraph` and runs the full loop

```bash
python 3_Reflexion_agent/main.py
```

---

### 4 — State Deep Dive

**Concepts:** `TypedDict` state, manual state management, `Annotated` reducers, `operator.add`, `StateGraph` basics.

Three standalone educational scripts that explore how LangGraph manages state — no LLM or API keys required. Each script builds a counter graph that increments a value from 0 to 5, but uses a different state management approach:

| Script | What it demonstrates |
|--------|---------------------|
| `basic_structure.py` | The simplest possible `StateGraph` with a plain `TypedDict` state. Each node reads and overwrites the entire state dict. |
| `complex_and_manual_structure.py` | Manually tracking nested state fields. The graph stores a history list of all intermediate values alongside the current counter, showing how to build richer state structures without special annotations. |
| `declarative_annotated_state_tranformation.py` | Uses Python's `Annotated` type hint with `operator.add` as a reducer. LangGraph automatically merges node return values into the state — nodes no longer need to return the full state, only the fields they update. |

```bash
python 4_state_deepdive/basic_structure.py
python 4_state_deepdive/complex_and_manual_structure.py
python 4_state_deepdive/declarative_annotated_state_tranformation.py
```

---

### 5 — Custom ReAct with LangGraph

**Concepts:** Manual ReAct loop, `StateGraph`, custom `reason_node` and `act_node`, `AgentAction` / `AgentFinish`, conditional edges.

While project 1 uses LangChain's high-level `initialize_agent`, this project builds the same ReAct (Reason + Act) loop from scratch using `StateGraph`. This gives full visibility into the mechanics:

- **`reason_node`** — calls the LLM with the current message history. If the LLM decides to use a tool, it returns an `AgentAction`; if it has a final answer, it returns `AgentFinish`.
- **`act_node`** — receives the `AgentAction`, executes the corresponding tool (Tavily search or date tool), and appends the result to the message history.
- A **conditional edge** after `reason_node` routes to `act_node` for tool calls or directly to `END` when the agent is done.

The ReAct prompt is pulled from LangChain Hub on first run. The example query is *"How many days ago was the latest SpaceX launch?"*.

**Key files:**
- `react_state.py` — state schema definition
- `agent_reason_runnable.py` — LLM chain with the ReAct prompt and tool binding
- `nodes.py` — `reason_node` and `act_node` implementations
- `react_graph.py` — assembles and runs the `StateGraph`

```bash
python 5_ReAct_using_langgraph/react_graph.py
```

> Requires internet access on first run to pull the prompt from LangChain Hub.

---

### 6 — Chatbot Progression

**Concepts:** `StateGraph` with `add_messages` reducer, `ToolNode`, `MemorySaver`, `SqliteSaver`, multi-turn conversation, persistent checkpointing.

Four scripts that build the same chatbot incrementally, each adding one new capability:

```bash
python 6_chatbot/1_basic_chatbot.py           # Stateless REPL — no memory between turns
python 6_chatbot/2_chatbot_with_tools.py      # + Tavily web search via ToolNode + conditional routing
python 6_chatbot/3_chatbot_with_memory.py     # + MemorySaver: remembers the full conversation in-memory
python 6_chatbot/4_chatbot_with_sqlite_memory.py  # + SqliteSaver: conversation persists across restarts
```

**What each script adds:**

- **`1_basic_chatbot.py`** — A minimal `StateGraph` with a single `chatbot` node. The state uses LangGraph's built-in `add_messages` reducer so messages accumulate automatically. Runs in a REPL loop; type `quit` to exit. No memory between script runs.
- **`2_chatbot_with_tools.py`** — Binds `TavilySearch` to the LLM and adds a `ToolNode` to the graph. A conditional edge after the `chatbot` node checks whether the last message contains a tool call and routes accordingly, creating a tool-use loop.
- **`3_chatbot_with_memory.py`** — Wraps the compiled graph with `MemorySaver` as the checkpointer. Each conversation is keyed by a `thread_id` config value, so the LLM retains context across all turns within a session.
- **`4_chatbot_with_sqlite_memory.py`** — Replaces `MemorySaver` with `SqliteSaver`, writing checkpoints to `checkpoint.sqlite`. The conversation survives process restarts — re-run the script with the same `thread_id` to continue where you left off.

> `checkpoint.sqlite`, `.sqlite-shm`, and `.sqlite-wal` files in `6_chatbot/` are already committed to the repo from a previous run.

---

### 7 — Human-in-the-Loop

**Concepts:** `interrupt()`, `Command`, `MemorySaver`, `interrupt_before`, human feedback integration, graph resumption.

Five files that explore how to pause a running graph, collect human input, and resume execution — a critical pattern for approval workflows, content review, and interactive agents.

**Python scripts:**

```bash
python 7_human_in_loop/1_using_input().py   # LinkedIn post generator with inline human approval
python 7_human_in_loop/2_command_class.py   # Demonstrates the Command class for explicit flow control
python 7_human_in_loop/5_multi_turn.py      # Iterative refinement using interrupt() + Command(resume=...)
```

- **`1_using_input().py`** — The LLM generates a LinkedIn post. The script pauses and asks the human to approve or provide feedback. If feedback is given, the LLM regenerates with the critique in context. This loop continues until the human approves or types `exit`.
- **`2_command_class.py`** — A clean demo of LangGraph's `Command` object, which lets nodes explicitly control which node runs next and what state updates to apply, going beyond simple conditional edges.
- **`5_multi_turn.py`** — A more sophisticated LinkedIn post generator using `interrupt({})` to suspend the graph mid-execution, collect human feedback via `Command(resume=...)`, and re-enter the graph. The loop continues until the human types `done`.

**Jupyter notebooks:**

| Notebook | What it covers |
|----------|---------------|
| `3_resume.ipynb` | Uses `interrupt()` inside a node paired with `MemorySaver`. The graph pauses at `node_b` and waits; the human provides a value (`"c"` or `"d"`) to control which branch runs next. |
| `4_approval.ipynb` | Uses `interrupt_before=["tool_node"]` when compiling the graph. The graph automatically pauses before every tool execution, giving the human a chance to inspect the pending tool call and either approve or cancel it. |
| `practice.ipynb` | A three-node practice graph where every node calls `interrupt()` and waits for user input before appending its result to the shared state string. |

---

### 8 — RAG Agent

**Concepts:** ChromaDB, `AzureOpenAIEmbeddings`, LCEL chains, `StateGraph` for RAG routing, topic classification, retrieval grading, question rewriting, `MemorySaver` for multi-turn RAG.

All four notebooks use the same six in-memory documents about a fictional gym — **"Peak Performance Gym"** — covering its history, hours, membership plans, classes, trainers, and facilities. ChromaDB is used entirely in-memory (no disk persistence). Open each notebook in Jupyter or VS Code and run all cells top to bottom.

| Notebook | Pattern | What it adds |
|----------|---------|-------------|
| `1_basic_rag.ipynb` | LCEL chain | Embed docs into Chroma → MMR retriever → prompt → LLM → `StrOutputParser`. The simplest possible RAG pipeline. |
| `2_classification_driven_retrieval.ipynb` | LangGraph `StateGraph` | Adds a classification node that checks whether the question is gym-related before retrieving. Off-topic questions are rejected without hitting the retriever. |
| `3_RAG_powered_tool_calling.ipynb` | Tool-calling RAG | Wraps the retriever as a `create_retriever_tool` and adds an `off_topic` tool. The LLM uses tool calling to decide whether to retrieve or reject — no hardcoded routing logic. |
| `4_advanced_multistep_RAG_system.ipynb` | Multi-step pipeline | Full pipeline: question rewriting (for follow-up questions in multi-turn chat) → topic classification → retrieval → document relevance grading → optional question refinement (up to 3 retries if docs are irrelevant) → answer generation → `cannot_answer` fallback. Uses `MemorySaver` for conversation history. |

> This is the only project that requires both a **chat** and an **embeddings** Azure deployment. Set the `AZURE_OPENAI_EMBEDDINGS_*` variables in your `.env` file.

---

### 9 — Multi-Agent Architecture

**Concepts:** Subgraph composition, `MessagesState`, `create_react_agent`, supervisor pattern, `Command`-based routing, `PythonREPLTool`.

Two notebooks covering how multiple agents can be composed into a single graph.

**Open in Jupyter or VS Code and run all cells.**

**`1_subgraphs.ipynb`** — Demonstrates LangGraph subgraph composition. A complete Tavily search agent is built as its own compiled `StateGraph` (the subgraph). This subgraph is then embedded as a node inside a larger parent graph. The notebook shows two embedding approaches: direct embedding when the subgraph shares the parent state schema, and wrapping it in a transformation function when the schemas differ.

**`2_supervisor_multi_agent_architecture.ipynb`** — A five-agent system where a **Supervisor** LLM routes incoming tasks to the right specialist using structured output:

| Agent | Role |
|-------|------|
| **Supervisor** | Reads the task and decides which agent to invoke next using `Literal["enhancer", "researcher", "coder"]` structured output. |
| **Enhancer** | Takes vague or underspecified user prompts and rewrites them into clear, detailed instructions before any work begins. |
| **Researcher** | A `create_react_agent` with `TavilySearch` — gathers facts, news, or any information that requires live web access. |
| **Coder** | A `create_react_agent` with `PythonREPLTool` — executes Python code for calculations, data processing, or anything computational. |
| **Validator** | Reviews the final answer for quality and completeness. Either approves it (ends the graph) or sends it back to the Supervisor for another round. |

> **Warning:** `PythonREPLTool` executes real Python code in your local environment. Run this notebook in a sandboxed or isolated environment.

---

### 10 — Multi-Agent with FastAPI

**Concepts:** FastAPI, Pydantic request/response models, wiring a compiled LangGraph agent into an HTTP endpoint.

This project takes the Tavily search agent from project 9 and wraps it behind a production-style FastAPI REST API. `agent.py` builds and compiles the LangGraph `StateGraph` (Azure chat LLM + Tavily tool + `ToolNode`). `main.py` imports the compiled app and mounts it on two routes.

**Start the server:**
```bash
uvicorn 10_multi_agent_with_fastapi.main:app --reload
```

The server starts at `http://localhost:8000`. Use any HTTP client (curl, Postman, or a browser) to interact with it:

```bash
# Health check
curl http://localhost:8000/

# Query the agent
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"messages": "What is the latest news about LangGraph?"}'
```

**Endpoints:**

| Method | Path | Request Body | Description |
|--------|------|--------------|-------------|
| `GET` | `/` | — | Returns `{"status": "ok"}` — confirms the server is running |
| `POST` | `/query` | `{"messages": "your question"}` | Runs the LangGraph agent and streams back the final AI response |

**Key files:**
- `agent.py` — builds the `StateGraph`, binds Tavily as a tool, compiles the graph
- `main.py` — FastAPI app with route definitions and request/response models

---

## Notes

- **SSL certificates:** Projects 6, 7, 9, and 10 apply a manual SSL fix using `certifi`. If you encounter SSL verification errors on Windows, ensure `certifi` is installed (`pip install certifi`) and that your system certificates are up to date.
- **Jupyter notebooks:** Projects 8 and 9 are `.ipynb` notebooks. Open them in VS Code with the [Jupyter extension](https://marketplace.visualstudio.com/items?itemName=ms-toolsai.jupyter) installed, or run `jupyter lab` from the repo root after activating your virtual environment.
- **SQLite persistence files:** `checkpoint.sqlite`, `checkpoint.sqlite-shm`, and `checkpoint.sqlite-wal` in `6_chatbot/` are created by project 6-4's `SqliteSaver` checkpointer. They are safe to commit or delete — the script recreates them on next run.
- **LangChain Hub:** Project 5 fetches the ReAct prompt from LangChain Hub at runtime. This requires internet access. If you have a LangSmith account, set `LANGCHAIN_API_KEY` in your `.env` to avoid rate limits.
- **Deactivating the virtual environment:** When you are done working, run `deactivate` in your terminal to exit the virtual environment.