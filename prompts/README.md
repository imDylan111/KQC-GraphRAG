# Prompts

The GraphLLM arbiter uses the system prompt in `arbiter_system_prompt.txt` and
the user template in `arbiter_user_template.txt`. The implementation is in
`code/run_arbiter.py`.

Important properties:

- The patient diagnosis is **not** provided.
- Patient filenames are **not** provided.
- Only the de-identified patient context and candidate graph paths are sent.
- Every returned `path_id` is validated against the candidate set; invalid IDs
  trigger a deterministic fallback.
- The LLM scores evidence; it does not output the final diagnosis.
