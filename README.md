# 🚀 (Yet Another) Agentic Job Scout

### Because finding a job shouldn't feel like a full-time job.

Meet **Agentic Job Scout**: your tireless, browser-wielding job-hunting sidekick. Give it some keywords, a location, and a language, point it at a bunch of careers websites, and let the agents do the legwork.

It explores careers pages, hunts down vacancy links, and figures out which jobs are actually relevant to your search. Less tab-hopping, more opportunities.

## 🧠 Not Just Another Scraper

Agentic Job Scout uses a **multi-agent architecture**, where each component has a job of its own (pun absolutely intended).

- 🌐 **BrowserNavigationAgent** — explores careers websites and figures out how to navigate them.
- 🔍 **VacancyFilterAgent** — evaluates candidate vacancies and finds the ones that match your search criteria.
- ⚡ **Deterministic URL filtering** — narrows down candidate links before semantic filtering.

But here's where things get interesting...

## 📈 It Learns. It Remembers. It Gets Faster.

Agentic Job Scout features **experience-based self-learning**.

Every successful navigation strategy can be saved and reused. Experiences are associated with applicant tracking system (ATS) platforms and other careers website providers, so the application can recognize familiar websites and avoid rediscovering how to navigate them.

Here's how the magic happens:

1. 🧠 **Remember:** Retrieve previously stored navigation experiences for each target website.
2. 🤖 **Replay:** If an experience exists, `ExperienceBasedNavigator` attempts to replay it using deterministic browser automation.
3. 🔄 **Fallback:** If no experience exists, or replay fails, `BrowserNavigationAgent` takes over and explores the website using an LLM, leveraging RAG to retrieve similar page states and relevant navigation steps from previously learned experiences.
4. 💾 **Learn:** Successful navigation experiences are stored in full, with individual page states converted into vector embeddings. This enables both deterministic experience replay and RAG-based retrieval of similar navigation steps across websites.
5. 🎯 **Filter:** Vacancy URLs are collected, filtered deterministically, and passed to `VacancyFilterAgent` for semantic matching.

## 🧭 Navigation Gets Smarter (And Faster!)

Agentic Job Scout doesn't just store navigation experiences. It uses them to improve subsequent navigation, reducing the number of LLM iterations needed to explore career websites.

### 🔁 1. Learning Across Runs: Same Website

The agent initially needed **11 iterations** to navigate Adyen's careers website. After saving and reusing its navigation experience, a subsequent run completed the same task in just **9 iterations**.

**First run — 11 iterations**

<img src="screenshots/across-runs-1.png" alt="First run" width="700">

**Subsequent run — 9 iterations**

<img src="screenshots/across-runs-2.png" alt="First run" width="700">

### 🔁 2. Learning Across Websites: Same ATS Platform

Navigation knowledge can also transfer between different companies using the same applicant tracking system (ATS).

For example, both Lightning AI and Moloco use Greenhouse-hosted career pages. After navigating the first website, the agent can reuse relevant page-state experiences when exploring the second.

The result? Navigation reduced from **5 iterations to just 1**.

**Cross-website learning — Greenhouse**

<img src="screenshots/same-run.png" alt="Greenhouse.io cross-website learning" width="700">

### The Learning Loop

```text
                 🎯 Target Career Site URLs
                       |
              🧠 Retrieve Experiences
                       |
             +---------+---------+
             |                   |
      Experience Found      No Experience
             |                   |
   ExperienceBasedNavigator      |
             |                   |
       +-----+-----+             |
       |           |             |
    Success      Failure         |
       |           |             |
       |           +------+------+
       |                  |
       |       BrowserNavigationAgent
       |                  |
       +--------+---------+
                |
        ✅ Successful Results
                |
        💾 Store New Experiences
                |
        🔗 Collect Vacancy Links
                |
        ⚡ Deterministic URL Filter
                |
        🤖 VacancyFilterAgent
                |
        🎉 Matching Vacancies!
```

Navigation experiences are stored in a local **SQLite database**, while individual page states are embedded using **HuggingFace Embeddings** and stored in **ChromaDB** for similarity-based retrieval. This gives Agentic Job Scout both deterministic experience replay and RAG-powered navigation knowledge. It remembers what it learned, even after it exits. No need to teach it the same website twice!

## 🛠️ Under the Hood

A few familiar tools make all this possible:

| Technology | What it does |
|---|---|
| 🐍 Python | Powers the application |
| 🎭 Playwright | Handles browser automation |
| 🦜 LangChain | Provides agent orchestration and LLM integration |
| 🧬 Chroma | Stores individual pages as embeddings |
| 🗄️ SQLite | Stores navigation experiences |
| 🧠 OpenAI, Anthropic & Google Gemini | Provide the reasoning capabilities |

Multiple reasoning-model providers are supported through a unified LangChain interface.

The final matching vacancy URLs are printed to standard output.

**Ready to send your job-hunting sidekick to work?**

## 🐳 The Docker Way (Recommended!)

Don't fancy setting up Python environments, installing browser dependencies, or wrestling with Chromium? We've got you covered!

Agentic Job Scout can run inside Docker, with all its dependencies and browser automation requirements packaged neatly into a container.

### 1. Build the Docker image

From the project root, run:

```bash
docker build -t agentic-job-scout .
```

That's it! Your job-hunting sidekick now has its own little home.

### 2. Configure your API key

Pass your chosen LLM provider's API key as an environment variable when starting the container.

For OpenAI:

```bash
-e OPENAI_API_KEY=<YOUR_API_KEY>
```

For Anthropic:

```bash
-e ANTHROPIC_API_KEY=<YOUR_API_KEY>
```

### 3. Launch the job hunt 🚀

Run Agentic Job Scout using:

```bash
docker run --rm \
  -v "$HOME/jscout_datastore:/app/datastores" \
  -e OPENAI_API_KEY=<YOUR_API_KEY> \
  agentic-job-scout \
  --urls "https://careers.adyen.com/" \
  --keywords "Software Engineer" \
  --location "Netherlands" \
  --language "English" \
  --headless "True"
```

### 💾 Give Your Agent a Long-Term Memory

Here's the important bit:

```bash
-v "$HOME/jscout_datastore:/app/datastores"
```

This mounts a directory on your host machine (`~/jscout_datastore`) into the container at `/app/datastores`.

It is where Agentic Job Scout keeps its learned navigation experiences:

- 🗄️ **SQLite:** Stores successful navigation experiences.
- 🧬 **ChromaDB:** Stores embedded page states for similarity-based retrieval.

Why does this matter?

Containers are disposable. When you use `--rm`, Docker removes the container after execution. But your mounted datastore directory stays right where it is.

The next time you run Agentic Job Scout, it can access the same SQLite database and ChromaDB vector store. Its previous navigation experiences are still there!

You can even inspect, back up, or reuse the datastore directly from your host machine.

## 🥷 No Docker, No Fear: The Python Way

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your API key

Generate an API key for your chosen model provider and set it as an environment variable.

For OpenAI:

```bash
export OPENAI_API_KEY="your-api-key"
```

For Anthropic:

```bash
export ANTHROPIC_API_KEY="your-api-key"
```

### 3. Launch the job hunt

Navigate to the project directory and run:

```bash
python -m job_scout <ARGS>
```

### Example: Find Software Engineering Jobs

```bash
python -m job_scout \
  --urls "https://www.coolblue.nl/en/vacancies,https://catawiki.careers/vacancies,https://careers.adyen.com/" \
  --keywords "Software Engineer" \
  --location "Netherlands" \
  --language "English"
```

### Example: Bring Your Own Brain 🧠

Want to use Anthropic instead?

```bash
python -m job_scout \
  --urls "https://careers.example.com" \
  --keywords "Python Developer" \
  --location "Europe" \
  --language "English" \
  --model "claude-sonnet-4-6" \
  --provider "anthropic"
```

Don't forget to set `ANTHROPIC_API_KEY` before running it.

## 🎛️ Command-Line Controls

Give your agent a few instructions before it heads out.

| Argument | Required? | Description | Example |
|---|---|---|---|
| `--urls` | ✅ Yes | Comma-separated careers or vacancy website URLs | `https://careers.example.com` |
| `--keywords` | ✅ Yes | Job titles or search keywords | `Software Engineer` |
| `--location` | ✅ Yes | Preferred job location | `Netherlands` |
| `--language` | ✅ Yes | Required vacancy language | `English` |
| `--headless` | ❌ No | Run the browser without displaying its UI | `True` |
| `--model` | ❌ No | Select the LLM model | `claude-sonnet-4-6` |
| `--provider` | ❌ No | Select the LLM provider | `anthropic` |

## ⏰ Make It a Daily Habit

Why remember to look for jobs when your agent can do it for you? You can schedule Agentic Job Scout as a scheduled job (ex.: a cron job) and let it search for fresh opportunities every morning.

### 🐳 Docker Way 

To run it every day at **8:00 AM**, add the following to your crontab:

```cron
0 8 * * * docker run --rm \
  -v "$HOME/jscout_datastore:/app/datastores" \
  -e OPENAI_API_KEY="YOUR_API_KEY" \
  agentic-job-scout \
  --urls "https://catawiki.careers/vacancies,https://careers.adyen.com/" \
  --keywords "Software Engineer" \
  --location "Europe" \
  --language "English" \
  --headless "True" >> "$HOME/jobscout.log" 2>&1
```

The mounted datastore ensures your SQLite database and ChromaDB vector store persist across runs. Your agent picks up right where it left off!

### ⚔️ Python Way

Prefer running directly from your Python environment? No problem!

```cron
export OPENAI_API_KEY="your-api-key"
0 8 * * * cd /absolute/path/to/project && /absolute/path/to/venv/bin/python -m job_scout \
  --urls "https://catawiki.careers/vacancies,https://careers.adyen.com/" \
  --keywords "Software Engineer" \
  --location "Europe" \
  --language "English" \
  --headless "True" >> /absolute/path/to/jobscout.log 2>&1
```

Replace the project and virtual environment paths with your own.

Now go make coffee. Your agent has a job to do. ☕

Tested with Python 3.13. Unit and integration test cases can be run with `python -m pytest` command from the repo root.

### Happy job hunting! 🎯

*"May your searches be relevant, your navigation deterministic, and your vacancy list never-ending. Yet, may I forever remain the agent you no longer need!" - AJS*