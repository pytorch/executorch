---
name: no-comments
description: Review comments and docstrings before finalizing audio code changes.
---

# Review comments

1. When possible, ask a subagent to perform step 2. Give it only the review
   scope and the instructions in step 2.
2. Read the implementation and its callers. Preserve license headers and
   requirements imposed by external dependencies. Delete other comments by
   default, and classify each one. Being on a public API isn't a reason to
   keep a comment.

   - **REMOVE** comments that repeat the code, say an optional value has a
     default, give a range the code already checks, list values defined
     elsewhere, or record development history.
   - **KEEP** a comment only if a competent engineer would get something
     wrong without it, such as a unit, tensor layout, lifetime or side effect
     the code doesn't show.
   - **REDUCE** a comment to the part that passes the KEEP test.
   - **RECONSIDER** code that needs a comment to explain a workaround or
     fragile assumption.

3. Apply the findings. Simplify the code where possible and check that
   retained comments still match the implementation.
