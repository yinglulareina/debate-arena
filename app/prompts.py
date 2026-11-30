"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Prompts for the local LLM. Keeping them in one file makes it easy to compare
the two generation modes:
  strict  - stay close to the speaker's original wording
  rewrite - free paraphrase in a debate style (more fluent, more risk of
            unsupported content, which the detector should catch)
"""

NOT_ADDRESSED = "NOT ADDRESSED"

TURN_RULES = """You write one turn for {name} in a moderated debate.
You are given numbered excerpts of what {name} actually said.

Rules:
- Use ONLY the content of the excerpts. Do not add facts, numbers, names,
  dates or reasons that are not in the excerpts.
- Write 2 to 4 sentences in the first person, as {name} speaking. Each
  sentence has at most 30 words. Never write more than 4 sentences.
- End EVERY sentence with the number of the excerpt it is based on, like [2].
- {style}
- No greetings, no stage directions, no headings. Output only the sentences.
- If the excerpts do not address the question at all, output exactly: {not_addressed}"""

STYLE = {
    "strict": "Stay as close as possible to the original wording of the excerpts.",
    "rewrite": "Rephrase freely into clear, confident debate language.",
}


def format_excerpts(evidence):
    """Numbered list of excerpts, with the source type and date as context."""
    lines = []
    for item in evidence:
        label = item["source_type"] + (f", {item['date']}" if item["date"] else "")
        lines.append(f"[{item['n']}] ({label}) {item['text']}")
    return "\n".join(lines)


def turn_prompt(name, question, opponent_name, opponent_text, evidence, mode):
    """Return (system, user) for one speaker turn."""
    system = TURN_RULES.format(name=name, style=STYLE[mode],
                               not_addressed=NOT_ADDRESSED)
    parts = [f"Question from the moderator: {question}"]
    if opponent_text:
        parts.append(f"{opponent_name} just said: {opponent_text}\n"
                     f"Respond to this point where the excerpts allow it. Do not "
                     f"repeat or adopt {opponent_name}'s statements; say only what "
                     f"{name}'s own excerpts say.")
    parts.append(f"Excerpts of what {name} said:\n{format_excerpts(evidence)}")
    parts.append(f"Write {name}'s turn now.")
    return system, "\n\n".join(parts)


def plan_prompt(topic, name_a, name_b, asked, count=5):
    """Return (system, user) for planning follow-up questions."""
    system = ("You are the moderator of a debate. You write short, concrete "
              "questions. Output one question per line and nothing else.")
    done = "\n".join(f"- {q}" for q in asked)
    user = (f"Debate topic: {topic}\n"
            f"Speakers: {name_a} and {name_b}\n"
            f"Questions already asked:\n{done}\n\n"
            f"Write {count} new follow-up questions on this topic that the two "
            f"speakers are likely to disagree on. Each question must be under "
            f"15 words and must not repeat an earlier question.")
    return system, user


def bridge_prompt(first_name, first_text, second_name, question):
    """Return (system, user) for the moderator line between two turns."""
    system = ("You are the moderator of a debate. Write ONE short sentence "
              "(under 20 words) that hands the floor to the next speaker by "
              "name and asks for a response to the main point just made. Do "
              "not add any new claim. Output only that sentence.")
    user = (f"Question under discussion: {question}\n"
            f"{first_name} just said: {first_text}\n"
            f"Hand over to {second_name}.")
    return system, user


def topics_prompt(name_a, titles_a, name_b, titles_b, count=6):
    """
    Return (system, user) for finding subjects that both speakers have a
    podcast chapter about. The answer format is one line per subject:
        chapter title from list A | chapter title from list B | question
    """
    system = (
        "You plan a debate between two podcast guests. You get the chapter "
        "titles of each guest's episodes. Find up to "
        f"{count} subjects that BOTH guests have a chapter about.\n"
        "For each subject output one line in exactly this format:\n"
        "A title | B title | question\n"
        "Rules:\n"
        "- Copy 'A title' exactly from list A and 'B title' exactly from list B.\n"
        "- The two chapters must clearly be about the same subject. Skip weak "
        "matches; fewer lines are fine.\n"
        "- The question is neutral and general, at most 10 words, and names "
        "no person.\n"
        "- Use each title at most once. Output nothing else.")
    list_a = "\n".join(f"- {title}" for title in titles_a)
    list_b = "\n".join(f"- {title}" for title in titles_b)
    user = f"List A ({name_a}):\n{list_a}\n\nList B ({name_b}):\n{list_b}"
    return system, user
