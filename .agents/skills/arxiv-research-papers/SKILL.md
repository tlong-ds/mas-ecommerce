---
name: arxiv-research-papers
description: Find and synthesize AI research papers from arXiv. Use when the user wants a literature review, paper summary, research landscape, or sourced synthesis from arXiv publications.
license: ISC
metadata:
  author: customized
  version: "0.1.1"
---

# arXiv Research Papers

Use this to create a sourced literature review primarily using arXiv for AI research papers.

## Onboarding Interview

Infer the topic, source constraints, target count, and output format from context. If the topic is clear, proceed immediately.

Ask at most 1-3 concise questions only if blocked, such as the topic, target paper count, or required date constraints.

## arXiv Collection Plan

Search for papers on arXiv. You can use the arXiv API (`https://export.arxiv.org/api/query?search_query=...`) or general web searches to find arXiv links, and then use your built-in tools (like `read_url_content`) to read the abstracts or paper contents.

Target source types:

- academic papers from arXiv

## Parallel Work

If appropriate, use sub-agents or equivalent parallel task runners:

- Paper searcher
- Abstract synthesizer
- Synthesis and citation reviewer

## Paper Synthesis

DO NOT rely on automated scripts to just dump raw text into the output fields. You MUST use your own reasoning capabilities (or spawn subagents) to actually read the abstracts or paper contents via `read_url_content`. For each paper, meaningfully synthesize the information to extract specific methodologies, findings, limitations, and relevance. Never leave fields as "N/A" or "Refer to abstract".

## Final Deliverable

The final output should be a Literature Matrix saved as an Excel (`.xlsx`) file. 

To accomplish this:
1. Compile the synthesized paper summaries into structured data and save it as a temporary JSON file (e.g., `temp_papers.json`). The JSON objects should have the following keys:
   - **Title**
   - **Authors**
   - **Year**
   - **arXiv URL**
   - **Research Problem/Question**
   - **Methodology**
   - **Key Findings/Results**
   - **Limitations**
   - **Relevance to Topic**

2. Execute the included Python script to convert this JSON into an Excel file:
   `python .agents/skills/arxiv-research-papers/scripts/generate_matrix.py temp_papers.json literature_matrix_<topic>.xlsx`

If the user also wants a markdown summary, you may provide a brief overview in the chat, but the primary deliverable MUST be the generated Excel file.

## Quality Bar

- Every major claim should trace to a source.
- Provide direct links to the arXiv papers.
