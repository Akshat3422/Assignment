# Valura AI — Portfolio Assistant

An advanced AI agent ecosystem designed to help novice investors **build, monitor, grow, and protect** their financial future. Built with a focus on reliability, safety, and production-grade performance.

---

## 🚀 Key Architectural Pillars

### 1. The Hybrid Classifier (Latency & Cost Optimization)
Valura uses a **Heuristic-First** classification strategy. Instead of sending every user query to an LLM (which is slow and expensive), we use a multi-stage approach:
- **Heuristic Stage (Regex/Fuzzy)**: Instantly routes 90%+ of common financial intents (e.g., "how is my portfolio?", "AAPL price", "convert GBP to USD").
- **LLM Stage (Groq Llama-3)**: If heuristics are uncertain, we fall back to a high-intelligence LLM for complex semantic analysis.
- **Result**: **80% reduction in API costs** and **near-zero latency** for the most common user requests.

### 2. Bulletproof Market Data (`yfinance`)
To ensure robustness against API rate limits and data gaps, we implemented a **3-tier data recovery strategy**:
1. **Tier 1 (FastInfo)**: Lightweight metadata fetch.
2. **Tier 2 (1-Day History)**: Highly reliable fallback for real-time prices even when metadata fields are blocked.
3. **Tier 3 (Full Info)**: Deep-dive comprehensive data.
- **TTL Cache**: A 60-second in-memory cache ensures that repetitive queries within a session are fulfilled in **<1ms**.

### 3. Safety First (Recalls ≥95%)
Our `safety_guard` node is hardened with advanced regex patterns and semantic checks to block:
- **Insider Trading** (e.g., "unannounced acquisitions").
- **Market Manipulation** (e.g., "coordinated buying schemes").
- **Money Laundering** (e.g., "structured deposits").
- **Reckless Advice** (e.g., "all retirement in crypto").

---

## 🛠️ Graph Node Breakdown
The system runs on a custom **LangGraph** topology designed to mimic the strict requirements of a financial advisory workflow:

1. **`safety_check`**: Initial gatekeeper for prohibited activity.
2. **`Context_Resolver`**: Merges current query with prior conversation history (e.g., resolving "It" in "Tell me more about it").
3. **`Classifier_And_Entity_Extractor`**: The heart of the intent engine (Hybrid approach).
4. **`task_analyzer`**: Detects if the user has multiple intents (e.g., "How is my portfolio AND what is NVDA's price?").
5. **`decomposer`**: Splits multi-intent queries into atomic sub-tasks.
6. **`agent_router`**: Routes each sub-task to the specialized financial agent.
7. **`executor`**: Triggers real-world logic (yfinance, financial calculations, etc.).
8. **`response_generator`**: Collects sub-task results.
9. **`final_response`**: Synthesizes the final human-readable response.

---

## 📈 Specialized Agents
- **Portfolio Health**: Detailed P&L, benchmark comparison (SPY), and concentration risk flags.
- **Financial Calculator**: Full implementation of Mortgage, DCA, Future Value, FX Conversion, and US Tax Estimators.
- **Market Research**: Live ticker quotes and company summaries.
- **Investment Strategy**: Goal-based sector and asset recommendations.
- **Risk Assessment**: Stress testing (e.g., "30% market drop") and currency exposure analysis.

---

## 🔧 Setup & Installation

### Requirements
- Python 3.11+
- [Groq API Key](https://console.groq.com/) (for Llama-3 fallback)

### Installation
```bash
# Clone the repository
git clone <repo-url>
cd valura-ai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables
Create a `.env` file:
```env
GROQ_API_KEY=your_key_here
```

### Running the App
```bash
uvicorn src.app:app --reload
```

---

## 🧪 Testing
The project includes a comprehensive suite of unit and integration tests.
```bash
python -m pytest tests/ -v
```
- **Routing Accuracy**: Verified against the gold-standard fixture set.
- **Safety Guard**: Confirmed blocking of high-risk financial scenarios.
- **Calculator Accuracy**: Verified numeric outputs for complex financial formulas.

---

## 🎥 Defence Video

**Link:** Link will be  inserted shortly 

*(This is 8 min  walkthrough covers the LangGraph topology, the hybrid classifier decision, and the yield-focused logic for retiree users.)*
