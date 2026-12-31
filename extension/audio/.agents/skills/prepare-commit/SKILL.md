---
name: prepare-commit
description: Use when preparing to commit any changes to extension/audio/
---

Keep the summary and test plan concise. Explain *why* the change is necessary
and *what* it does in the summary. Show *how* you verified it in the test plan.

Use Markdown fenced code blocks for commands so reviewers can copy and run them.

For numerical comparisons, use a fenced `text` block with columns aligned
using spaces. Put units in the headings and report shared values once.
This keeps results readable in review tools that don't render Markdown tables.
