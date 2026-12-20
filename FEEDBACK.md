# Feedback — Designing AI Agents with LLMs and VLMs

Reviewed commit: `22ebfd3`

- Meeting 2: the MCP server bypasses your confirmation policy, so a delete through MCP runs without confirmation. Route MCP calls through the same policy check as the agent.
- Meeting 1: add a mock-client test that runs the whole agent loop; currently only the individual tools are tested.
- Meeting 4: each normal vision case ran only once. Run every case at least 3 times and report the worst run for the ambiguous case.
- All project work must be in English: translate the documents, evaluation questions, prompts and program messages that are in Polish.
- Add your full name and album number to the README.
