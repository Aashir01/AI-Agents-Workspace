# 03 · Deep Research & Report Service

Market research, due diligence and competitor monitoring delivered as **PDF, PowerPoint and Markdown**.

**Builds on:** Deep Research (wk 2) · Deep Agents (planning, virtual filesystem, sub-agents) · slide skill (wk 4)

## Architecture (deep agent)

```
brief ─► Planner (structured ResearchPlan: questions + outline, todo list)
      ─► N researcher sub-agents in parallel ── web_search + web_fetch (Claude server tools)
      │                                       └─ search_corpus (your internal library, offline too)
      │      each writes findings + sources to a shared virtual filesystem (/notes/*.md)
      ─► Critic (reflection): finds coverage gaps → follow-up questions → more sub-agents (bounded rounds)
      ─► Writer (structured Report: summary, findings, sections, tables, recommendations, sources)
      ─► Verifier: drops sources not in the evidence, flags numbers not found in any note
      ─► Renderers: Markdown · PDF (reportlab) · PPTX (python-pptx, auto-paginated slides) · JSON
```

Modes: `market`, `due_diligence`, `competitor`. In **competitor monitoring**, pass the previous run's JSON with
`--previous` and the report opens with a *What changed* section.

## Run

```bash
python -m deep_research "AI customer support agents" --mode market
python -m deep_research "Sierra" --mode due_diligence --formats pdf pptx
python -m deep_research "AI support vendors" --mode competitor --previous output/research/<last-run>.json
```

With `ANTHROPIC_API_KEY` set, researchers use Claude's live web search and web fetch (with citations).
Offline, they search the sample library in `data/corpus/` — **synthetic, illustrative data** for demos and tests;
drop your own PDFs/Markdown there to research internal documents.
