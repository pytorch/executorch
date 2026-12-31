---
name: no-comments
description: Review comments and docstrings before finalizing audio code changes.
---

# Review comments

1. When possible, ask a subagent to perform step 2. Give it only the review
   scope and the instructions in step 2.
2. Read the implementation and its callers. Preserve license headers and
   requirements imposed by external dependencies. Classify each remaining
   comment or block.

   - **REMOVE** comments that repeat the code, list values defined elsewhere,
     or record development history.
   - **KEEP** essential information the code cannot express more clearly.
   - **REDUCE** useful but verbose comments. For public APIs, keep details
     the signature omits, such as tensor shapes, units, ranges, side effects
     and behavior that depends on the mode.
   - **RECONSIDER** code that needs a comment to explain a workaround or
     fragile assumption.

3. Apply the findings. Simplify the code where possible and check that
   retained comments still match the implementation.
