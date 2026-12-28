import json
import queue
import re
import sys
import threading

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


CONTACTS = [
    {"name": "Sean Miller", "email": "sean.miller@example.com", "category": None},
    {
        "name": "Sean Parker",
        "email": "sean.parker@example.com",
        "category": "business/professional",
    },
    {
        "name": "Alice Chen",
        "email": "alice.chen@example.com",
        "category": "personal",
    },
    {
        "name": "Alice Rivera",
        "email": "alice.rivera@example.com",
        "category": None,
    },
    {
        "name": "Jordan Lee",
        "email": "jordan.lee@example.com",
        "category": "business/professional",
    },
]


def ai_match_contacts(query: str) -> list:
    if not query.strip():
        return []

    directory = "\n".join(
        f"- {contact['name']} <{contact['email']}> "
        f"(category: {contact['category'] or 'unknown'})"
        for contact in CONTACTS
    )
    model = ChatOpenAI(
        model="local-model",
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        temperature=0,
    )
    system_prompt = (
        "Match the user's requested email recipient to this contact directory. "
        "Understand first names, full names, context, and likely spelling "
        "mistakes. If a first name matches multiple contacts, return all of "
        "them. Only return exact canonical full names from the directory. "
        "Use only recipient-name evidence to choose identities. Ignore the "
        "email topic and relationship category when deciding who a name refers "
        "to. For example, a request to email Sean matches both Seans even if "
        "the message sounds professional. "
        "Return exactly one line in this format: MATCHES: Name One | Name Two. "
        "If there are no matches, return exactly: MATCHES: NONE. Do not add "
        "explanations or include unrelated contacts.\n\n"
        f"Contact directory:\n{directory}"
    )
    matcher = create_agent(
        model=model,
        tools=[],
        system_prompt=system_prompt,
    )
    response = invoke_with_spinner(
        matcher,
        {"messages": [{"role": "user", "content": query}]},
    )
    content = response["messages"][-1].content
    if not isinstance(content, str):
        raise RuntimeError("The contact matcher returned a non-text response.")
    match_line = next(
        (
            line.partition(":")[2].strip()
            for line in content.splitlines()
            if line.strip().casefold().startswith("matches:")
        ),
        None,
    )
    if match_line is None:
        raise RuntimeError(
            f"The contact matcher returned an invalid response: {content}"
        )
    if match_line.casefold() == "none":
        return []

    matches = [
        contact
        for contact in CONTACTS
        if re.search(
            r"\b" + re.escape(contact["name"]) + r"\b",
            match_line,
            re.IGNORECASE,
        )
    ]
    if not matches:
        raise RuntimeError(
            f"The contact matcher returned names not in the directory: {match_line}"
        )
    return matches


@tool
def find_contact(name: str) -> str:
    """Use the AI matcher to find likely contacts by name or spelling."""
    return json.dumps(ai_match_contacts(name))


def contact_matches(query: str) -> list:
    result = find_contact.invoke({"name": query})
    try:
        matches = json.loads(result)
    except json.JSONDecodeError as error:
        raise RuntimeError("The contact tool returned invalid JSON.") from error
    if not isinstance(matches, list):
        raise RuntimeError("The contact tool did not return a list.")

    canonical_contacts = {contact["name"]: contact for contact in CONTACTS}
    verified_matches = []
    for match in matches:
        if not isinstance(match, dict) or match.get("name") not in canonical_contacts:
            raise RuntimeError("The contact tool returned a contact not in the list.")
        verified_matches.append(canonical_contacts[match["name"]])
    return verified_matches


@tool
def send_email(approved_draft: str) -> str:
    """Simulate sending an approved email draft; no email is actually delivered."""
    if not approved_draft.strip():
        raise ValueError("Cannot approve an empty email draft.")
    return (
        "Demo only: no email was sent. Configure an email provider to deliver "
        "messages."
    )


def build_agent():
    model = ChatOpenAI(
        model="local-model",
        base_url="http://localhost:1234/v1",
        api_key="lm-studio",
        temperature=0,
    )
    system_prompt = (
        "Draft the email using the request and confirmed contact details in "
        "the user's message. That recipient is final; do not ask who it is. "
        "Use a professional tone for business/professional, a warmer tone for "
        "personal, and a neutral courteous tone for unknown. Output only these "
        "three fields, each on its own line: To: <confirmed contact name and "
        "email>, Subject: <subject>, Body: <email text>. Do not add a preface, "
        "contact-selection question, or any other text. Never send an email or "
        "claim that one was sent."
    )
    return create_agent(
        model=model,
        tools=[],
        system_prompt=system_prompt,
    )


def invoke_with_spinner(runnable, payload):
    results = queue.Queue()

    def invoke():
        try:
            results.put((True, runnable.invoke(payload)))
        except Exception as error:
            results.put((False, error))

    worker = threading.Thread(target=invoke, daemon=True)
    worker.start()
    spinner = "|/-\\"
    frame = 0
    while worker.is_alive():
        sys.stdout.write(f"\rWaiting for AI response {spinner[frame % len(spinner)]}")
        sys.stdout.flush()
        worker.join(timeout=0.1)
        frame += 1

    succeeded, result = results.get()
    if not succeeded:
        sys.stdout.write("\rAI request failed.                    \n")
        raise result
    sys.stdout.write("\rAI response received.                 \n")
    return result


def is_email_draft(content: str) -> bool:
    lines = [
        line.strip().lstrip("#*").strip().casefold()
        for line in content.splitlines()
    ]
    return all(
        any(line.startswith(f"{field}:") for line in lines)
        for field in ("to", "subject", "body")
    )


def is_contact_list_request(text: str) -> bool:
    lowered = text.casefold()
    asks_to_list = any(word in lowered for word in ("show", "list", "who", "see"))
    return "contact" in lowered and asks_to_list


def print_possible_recipients(names: list) -> None:
    print("Possible recipients:")
    for name in names:
        print(f"- {name}")


def ask_for_contact(candidate_names: list) -> str:
    print("\nChoose the intended contact from the AI's matches:")
    print_possible_recipients(candidate_names)
    while True:
        choice = input(
            "Enter the full contact name, or ask to show the matching contacts: "
        ).strip()
        if is_contact_list_request(choice):
            print_possible_recipients(candidate_names)
            continue
        if choice:
            return choice
        print("Enter a name or spelling to check against the contact list.")


def draft_email(agent, request: str, previous_draft: str = "", revision: str = "") -> str:
    if previous_draft:
        message = (
            f"Original request: {request}\n\n"
            f"Current draft:\n{previous_draft}\n\n"
            f"Revise it using these instructions:\n{revision}\n"
            "Keep the confirmed recipient from the current draft."
        )
        response = invoke_with_spinner(
            agent,
            {"messages": [{"role": "user", "content": message}]},
        )
        draft = response["messages"][-1].content
        if not isinstance(draft, str) or not draft.strip():
            raise RuntimeError("The model returned an empty or non-text email draft.")
        if not is_email_draft(draft):
            raise RuntimeError(
                "The model did not return a complete draft with To, Subject, and Body."
            )
        return draft

    candidates = contact_matches(request)
    while not candidates:
        print("The AI did not find a matching contact.")
        query = input("Enter another name or spelling, or type 'cancel': ").strip()
        if query.casefold() == "cancel":
            raise RuntimeError("Email drafting cancelled because no contact matched.")
        candidates = contact_matches(query)

    while len(candidates) > 1:
        selection = ask_for_contact([contact["name"] for contact in candidates])
        narrowed_candidates = contact_matches(selection)
        if len(narrowed_candidates) == 1:
            candidates = narrowed_candidates
            break
        if narrowed_candidates:
            candidates = narrowed_candidates
        else:
            print("The AI found no match for that reply. Try a name or spelling again.")

    selected_contact = candidates[0]
    category = selected_contact["category"] or "unknown"
    message = (
        f"{request}\n\n"
        f"Confirmed recipient: {selected_contact['name']} "
        f"<{selected_contact['email']}>\n"
        f"Recipient category: {category}\n"
        "The recipient is confirmed. Draft the email now; do not ask who "
        "the recipient is."
    )
    response = invoke_with_spinner(
        agent,
        {"messages": [{"role": "user", "content": message}]},
    )
    draft = response["messages"][-1].content
    if not isinstance(draft, str) or not draft.strip():
        raise RuntimeError("The model returned an empty or non-text email draft.")
    if not is_email_draft(draft):
        raise RuntimeError(
            "The model did not return a complete draft with To, Subject, and Body."
        )
    return draft


def review_draft(agent, request: str, draft: str) -> bool:
    while True:
        print("\n--- Email draft ---")
        print(draft)
        print("\nChoose: approve / revise / reject / reject and return")
        choice = input("> ").strip().casefold()

        if choice in {"approve", "a"}:
            print(send_email.invoke({"approved_draft": draft}))
            return True
        if choice in {"revise", "v"}:
            revision = input("How should it be revised? ").strip()
            if not revision:
                print("Please enter revision instructions.")
                continue
            draft = draft_email(agent, request, draft, revision)
            continue
        if choice in {"reject", "r"}:
            print("Draft rejected. You can enter another request.")
            return True
        if choice in {"reject and return", "return", "x"}:
            print("Draft rejected. Returning to the terminal.")
            return False

        print("Enter approve, revise, reject, or reject and return.")


def main() -> None:
    agent = build_agent()
    print("Email draft assistant. Type 'quit' to exit.")

    while True:
        request = input("\nWhat email would you like to draft? ").strip()
        if request.casefold() in {"quit", "exit"}:
            break
        if not request:
            continue
        if is_contact_list_request(request):
            matches = contact_matches(request)
            if matches:
                print_possible_recipients([
                    f"{contact['name']} <{contact['email']}> "
                    f"(category: {contact['category'] or 'unknown'})"
                    for contact in matches
                ])
            else:
                print("The AI found no matching contacts.")
            continue

        draft = draft_email(agent, request)
        if not review_draft(agent, request, draft):
            break


if __name__ == "__main__":
    main()
