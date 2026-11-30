"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

LLM clients. OllamaLLM talks to a model that we serve ourselves with Ollama
(on the laptop or on the GCP machine). FakeLLM returns scripted text so the
rest of the system can be tested without a model.
"""

import re
import time


class OllamaLLM:
    def __init__(self, host, model):
        # Imported here so that tests do not need the ollama package.
        import ollama
        self.client = ollama.Client(host=host)
        self.model = model

    def stream(self, system, user, temperature=0.3, max_tokens=220, task="turn"):
        """Yield the answer piece by piece as the model generates it."""
        response = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            stream=True,
            options={"temperature": temperature, "num_predict": max_tokens},
            keep_alive="60m",   # keep the model in memory between requests
        )
        for part in response:
            text = part["message"]["content"]
            if text:
                yield text

    def complete(self, system, user, **options):
        return "".join(self.stream(system, user, **options))

    def warm_up(self):
        """Load the model into memory so the first request is not slow."""
        self.complete("Reply with OK.", "OK", max_tokens=2)


class FakeLLM:
    """
    Scripted replacement for the LLM.

    For a speaker turn it turns the first sentence of the first three
    excerpts into cited sentences. For planning it returns fixed questions.
    """

    def __init__(self, delay=0.0):
        self.delay = delay   # seconds between words, to imitate streaming

    def stream(self, system, user, temperature=0.3, max_tokens=220, task="turn"):
        if task == "plan":
            text = ("What is the biggest open problem?\n"
                    "How soon will this change everyday work?\n"
                    "What should researchers focus on next?")
        elif task == "topics":
            # Pair titles of list A and list B that share a word.
            part_a, _, part_b = user.partition("List B")
            titles_a = re.findall(r"^- (.+)$", part_a, re.MULTILINE)
            titles_b = re.findall(r"^- (.+)$", part_b, re.MULTILINE)
            lines = []
            for a in titles_a:
                for b in titles_b:
                    shared = set(a.lower().split()) & set(b.lower().split()) - {"and", "of"}
                    if shared and not any(b == line[1] for line in lines):
                        lines.append((a, b))
                        break
            text = "\n".join(f"{a} | {b} | What matters most about {a.lower()}?"
                             for a, b in lines)
        elif task == "bridge":
            name = re.search(r"Hand over to (.+?)\.", user)
            text = f"{name.group(1) if name else 'Next speaker'}, how do you respond to that?"
        else:
            sentences = []
            for number, body in re.findall(r"^\[(\d+)\] \([^)]*\) (.+)$", user, re.MULTILINE)[:3]:
                first = re.split(r"(?<=[.!?])\s+", body.strip())[0].rstrip(".!?")
                sentences.append(f"{first} [{number}].")
            text = " ".join(sentences)
        for word in re.findall(r"\S+\s*", text):
            if self.delay:
                time.sleep(self.delay)
            yield word

    def complete(self, system, user, **options):
        return "".join(self.stream(system, user, **options))

    def warm_up(self):
        pass
