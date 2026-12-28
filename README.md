# emAILLM

**Status: [IN PROGRESS]**

A small LangChain email-drafting prototype that runs in the terminal and uses a
local model served by LM Studio. The current focus is the terminal workflow;
more tools will be added over time, and web development will continue later.

## Current workflow

- Ask the assistant to draft an email, for example: `Draft an email to Sean about meeting tomorrow.`
- It looks up names and relationship categories in the sample contact list in `test.py`.
- Contact categories can be `business/professional`, `personal`, or `None`
  (unknown). The model uses the category to guide the email's tone; unknown
  contacts get a neutral, courteous tone rather than an assumed relationship.
- A LangChain contact-matching agent compares the request and any clarification
  with the full contact list, including likely spelling mistakes. It returns
  only plausible matches; if several remain, the terminal shows those names
  and asks the user to clarify before drafting.
- A terminal spinner appears while the model is responding.
- Review the draft and choose `approve`, `revise`, `reject`, or `reject and return`.
- `approve` currently calls a demo send tool. **It does not deliver email.** No
  email provider is configured.
- `reject` discards the draft and returns to the request prompt. `reject and
  return` discards it and exits the program.

The sample contacts use reserved `example.com` addresses and illustrative
categories. Set their categories as needed and replace their addresses with
real ones before connecting a real email provider.

## Run with LM Studio

1. Install and open [LM Studio](https://lmstudio.ai/).
2. Download a chat model that supports tool/function calling, then load it.
3. Open LM Studio's local server panel and start the OpenAI-compatible server
   on port `1234`.
4. Install the Python dependencies and start the terminal app from this folder:

   ```powershell
   python -m pip install -r requirements.txt
   python test.py
   ```

The app connects to `http://localhost:1234/v1` and uses `local-model` as the
model name. If your LM Studio server expects a different model name, update the
`model` value in `build_agent()` and `ai_match_contacts()` in `test.py`.
