\# RAG College Chatbot



An AI-powered college FAQ assistant built using Retrieval-Augmented Generation (RAG), semantic search, and a locally hosted Large Language Model.



\## Project Overview



This project helps students find college-related information through a conversational interface. Students can ask questions about admissions, courses, fees, scholarships, examinations, attendance, hostel facilities, and placements.



The system retrieves relevant information from a college FAQ knowledge base and uses it as context to generate grounded answers.



\## Key Features



\- Natural-language question answering.

\- Semantic FAQ retrieval.

\- Retrieval source transparency.

\- Answers grounded in retrieved FAQ content.

\- Explicit handling of information unavailable in the knowledge base.

\- Interactive Streamlit dashboard.

\- Local LLM inference using Ollama.



\## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Application development |

| Pandas and NumPy | Data processing |

| Sentence Transformers | Text embedding generation |

| all-MiniLM-L6-v2 | Embedding model |

| FAISS | Vector similarity search |

| Qwen 2.5:3B | Answer generation |

| Ollama | Local LLM runtime |

| Streamlit | Interactive user interface |



\## RAG Workflow



1\. College FAQ data is stored in a CSV file.

2\. Sentence Transformers converts FAQ content into embeddings.

3\. FAISS indexes the embeddings for similarity search.

4\. A student's question is converted into an embedding.

5\. FAISS retrieves relevant FAQ records.

6\. Retrieved information is supplied to Qwen through Ollama.

7\. The LLM generates an answer using the retrieved context.

8\. The dashboard displays the answer and retrieved sources.



\## Architecture



```text

Student Question

&#x20;      |

&#x20;      v

Sentence Transformer

&#x20;      |

&#x20;      v

Query Embedding

&#x20;      |

&#x20;      v

FAISS Vector Search

&#x20;      |

&#x20;      v

Relevant FAQ Records

&#x20;      |

&#x20;      v

Context Construction

&#x20;      |

&#x20;      v

Qwen 2.5:3B via Ollama

&#x20;      |

&#x20;      v

Grounded Answer

&#x20;      |

&#x20;      v

Streamlit Dashboard

&#x20;      |

&#x20;      v

Answer + Retrieved Sources

```



\## Retrieval Evaluation



The project includes a labelled development benchmark containing exact, paraphrased, indirect, and unanswerable questions.



The original production retrieval strategy achieved the following results on the 52-question combined development benchmark:



| Metric | Result |

|---|---:|

| Hit@1 | 90.70% |

| Hit@5 | 97.67% |

| MRR@5 | 93.22% |



Different embedding strategies were compared. The original Category + Question + Answer strategy was retained for production because it achieved stronger Hit@1 and MRR than the targeted experimental strategy.



These results represent development evaluation, not independent external validation.



\## Project Structure



```text

rag-college-chatbot/

├── data/

│   ├── college\_faq.csv

│   ├── faq\_embeddings.npy

│   ├── faq\_index.faiss

│   ├── faq\_vector\_mapping.csv

│   └── evaluation files

├── notebooks/

│   └── 01\_dataset\_exploration.ipynb

├── src/

│   ├── app.py

│   ├── create\_dataset.py

│   ├── document\_processor.py

│   ├── embeddings.py

│   ├── faiss\_store.py

│   ├── llm.py

│   └── retriever.py

├── tests/

│   ├── test\_retrieval.py

│   ├── evaluate\_retrieval.py

│   ├── evaluate\_out\_of\_scope.py

│   └── evaluation scripts

├── requirements.txt

└── README.md

```



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/mohansairishil5/rag-college-chatbot.git

cd rag-college-chatbot

```



\### 2. Create a virtual environment



```powershell

python -m venv venv

.\\venv\\Scripts\\Activate.ps1

```



\### 3. Install dependencies



```powershell

pip install -r requirements.txt

```



\### 4. Install Ollama



Download Ollama from https://ollama.com/



Pull the required model:



```powershell

ollama pull qwen2.5:3b

```



Ensure Ollama is running.



\### 5. Start the application



```powershell

streamlit run src/app.py

```



\## Limitations



\- Answers are restricted to the information available in the FAQ knowledge base.

\- The chatbot does not provide real-time college information.

\- Retrieval similarity scores are not probabilities or guaranteed confidence scores.

\- Answer quality depends on the knowledge base, retrieval results, and LLM generation.



\## Future Improvements



\- Expand the knowledge base with verified college documents.

\- Introduce hybrid keyword and semantic retrieval.

\- Evaluate on a larger independent test set.

\- Add PDF document ingestion.

\- Improve production deployment and monitoring.



\## Author



\*\*Mohan Sai Rishil\*\*



GitHub: https://github.com/mohansairishil5





