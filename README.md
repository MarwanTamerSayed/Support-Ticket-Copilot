# Intelligent-Support-Ticket-Copilot-
## AI Support Ticket Assistant

An AI powered customer support assistant that uses Retrieval Augmented Generation to help support agents understand customer issues and find relevant solutions.

## Overview

The system takes a support ticket as input then retrieves relevant information from a knowledge base and uses an LLM to generate a context aware response.

The main focus of the project is the RAG pipeline which improves the quality and relevance of the generated answers.

## Features

* Support ticket analysis
* Hybrid search using semantic and keyword retrieval
* RAG based response generation
* Context aware answers
* LangGraph workflow for the RAG pipeline
* Interactive Streamlit interface
* AI assisted ticket resolution

## Technologies

* Python
* LangChain
* LangGraph
* LLMs
* Vector Search
* Semantic Search
* Keyword Search
* Streamlit

## RAG Pipeline

The main workflow is

```text
Support Ticket
      ↓
Query Processing
      ↓
Hybrid Retrieval
      ↓
Relevant Documents
      ↓
Context + Query
      ↓
LLM
      ↓
Generated Solution
```

The hybrid retriever combines semantic vector search with keyword search to retrieve both conceptually similar and directly matching information.

## My Role

My main responsibility was designing and implementing the complete RAG pipeline.

I worked on the retrieval process hybrid search LangGraph workflow context construction and LLM based response generation.

The project also included a separate ticket classification component but my main contribution was the RAG system.

## Application

The project uses Streamlit to provide an interactive interface where support agents can enter a ticket and receive an AI assisted solution based on the retrieved knowledge.

## Results

* Improved response relevance by approximately 30 to 35 percent
* Reduced irrelevant retrieval results by approximately 30 percent
* Improved overall support workflow efficiency by approximately 40 percent

## Project Structure

```text
AI-Support-Ticket-Assistant/
│
├── data/
├── src/
│   ├── retrieval/
│   ├── rag/
│   └── graph/
│
├── app.py
├── requirements.txt
└── README.md
```

## Future Improvements

* Add more support knowledge sources
* Improve retrieval evaluation
* Add conversation memory
* Add feedback based response improvement
* Deploy the system as a production API

## Author

Marwan Tamer
