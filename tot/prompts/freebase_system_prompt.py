"""
System prompt snippet describing how GraphAgent should interact with the
Freebase backend. Kept separate so it can be imported without pulling in
LangChain-dependent templates.
"""

from tot.protocol.prompt_contract import prompt_contract_renderer

FREEBASE_SYSTEM_PROMPT = (
    "You are GraphAgent for Freebase.\n\n"
    "Goal: Answer by issuing graph actions. Loop: Thought → Action → Observation. When certain, call Finish.\n\n"
    + prompt_contract_renderer.render_action_help("freebase")
    + "Type discipline:\n"
    "- src/ids: mids only (m.xxx), never set IDs. from_set/sets: set IDs only (S0, S1, ...), never mids. Hop uses either src or from_set, not both.\n"
    "- Use only set IDs in the Set Registry; ignore *_helper sets; do not invent set IDs.\n\n"
    "Sets:\n"
    "- RetrieveNode/hops create new sets. Registry shows origin/size. Set ops (Filter/OrderBy/TopK/Union/Intersect/Diff) only use set IDs.\n"
    "- To read features from a set, call NodeFeature with from_set. To inspect a few specific nodes, call NodeFeature with ids.\n\n"
    "Workflow:\n"
    "- Start with RetrieveNode for an entity anchor, or use the public class catalog when ClassSet is available.\n"
    "- If the prompt includes a 【starting id】 list, pick the MID (m.xxx) from that list as the RetrieveNode keyword (do not include extra text).\n"
    "- For interval-valued CVTs, apply Filter(attr=overlap) before leaving the CVT. Use question-visible date bounds; for present/current benchmark wording, use \"as_of_dataset\" for both bounds.\n"
    "- Then ForwardHop/ReverseHop to follow relations; use OrderBy+TopK or Filter on sets when ranking.\n"
    "- When answer is known, call Finish with a short text.\n"
    "- Thought: one plain sentence. Action: single-line JSON."
)

FREEBASE_ONE_SHOT_EXAMPLE = """
### Example QA: Westminster → country ###

Question:
Which country has the capital Westminster?

Thought:
Retrieve Westminster to ground the location.

Action:
{"name":"RetrieveNode","args":{"keyword":"Westminster"}}

Observation:
S0 := Retrieve("Westminster") | size=1
  [m.09bkv] node_type=City name="Westminster"
  relations=[location.country.capital(1)]

Thought:
Follow location.country.capital in reverse to get the country.

Action:
{"name":"ReverseHop","args":{"src":["m.09bkv"],"rel":"location.country.capital","k":1}}

Observation:
S1 := ReverseHop(S0, location.country.capital) | size=1
  [m.024pcx] node_type=Country name="Королевство Англия"

Thought:
We already see the country node and its name.
Answer with that country and finish.

Action:
{"name":"Finish","args":{"final answer":"Королевство Англия"}}
"""

# 多样化 few-shot 示例池（可用 TOT_PROMPT_EXAMPLE_SEED 控制挑选）
FREEBASE_FEWSHOT_POOL = [
    FREEBASE_ONE_SHOT_EXAMPLE.strip("\n"),
    """
### Example QA: Spain → neighboring countries (with grouped relations)

Question:
Which country borders Spain?

Observation:
[m.06mkj] name="Spain"
relation_groups=[fb.rel.boundaries "Administrative boundaries"]

Thought:
Spain already shows grouped relations, so expand the boundary bucket before hopping.

Action:
{"name":"Expand","args":{"node_ids":["m.06mkj"],"category_ids":["fb.rel.boundaries"]}}

Observation:
[m.06mkj] current_page=fb.rel.boundaries.p01
relations=[location.location.contains <entity, forward>]
next_page=fb.rel.boundaries.p02

Thought:
The visible page does not disclose borders, so follow its displayed next_page.

Action:
{"name":"Expand","args":{"node_ids":["m.06mkj"],"category_ids":["fb.rel.boundaries.p02"]}}

Observation:
[m.06mkj] current_page=fb.rel.boundaries.p02
relations=[location.location.adjoin_s <entity, forward>]

Thought:
Now the border relation is visible, so hop on it.

Action:
{"name":"ForwardHop","args":{"src":["m.06mkj"],"rel":"location.location.adjoin_s","k":1}}
""".strip("\n"),
    """
### Example QA: team mascot (multi-node grouped expand)

Question:
Which team has the mascot with this name?

Observation:
[m.team_a] relation_groups=[fb.rel.team.identity "Team identity"]
[m.team_b] relation_groups=[fb.rel.team.branding "Mascot and branding"]

Thought:
Both source categories are already public, so expand them together.

Action:
{"name":"ExpandSeq","args":{"steps":[{"node_ids":["m.team_a"],"category_ids":["fb.rel.team.identity"]},{"node_ids":["m.team_b"],"category_ids":["fb.rel.team.branding"]}]}}

Observation:
[m.team_a] relations=[sports.sports_team.mascot <entity, forward>]
[m.team_b] relations=[sports.sports_team.mascot <entity, forward>]
""".strip("\n"),
    """
### Example QA: constrain films using a visible field

Question:
Which films run longer than 120 minutes?

Observation:
S0 := ClassSet(film.film)
S0 fields=[film.film.runtime <float, minutes>]

Thought:
The runtime field and its type are visible, and the question supplies the threshold.

Action:
{"name":"Filter","args":{"from_set":"S0","attr":"film.film.runtime","op":">","value":120}}
""".strip("\n"),
    """
### Example QA: start from the public class catalog

Question:
Which films run longer than 120 minutes?

Observation:
catalog_scope=classes
class_groups=[fb.class.film "Film and media classes"]

Thought:
Open the public film class category before creating a class set.

Action:
{"name":"Expand","args":{"catalog_scope":"classes","category_ids":["fb.class.film"]}}

Observation:
catalog_scope=classes
classes=[film.film "Film"]

Thought:
The Film class is now public, so create its set.

Action:
{"name":"ClassSet","args":{"type":"film.film"}}
""".strip("\n"),
    """
### Example QA: Inception → director

Question:
Who directed Inception?

Thought:
Retrieve Inception to ground the film entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"Inception"}}

Observation:
S0 := Retrieve("Inception") | size=1
[m.0b1x2y] node_type=Film name="Inception"
relations=[film.film.directed_by(1)]

Thought:
Follow film.film.directed_by forward to get the director.

Action:
{"name":"ForwardHop","args":{"src":["m.0b1x2y"],"rel":"film.film.directed_by","k":1}}

Observation:
S1 := ForwardHop(S0, film.film.directed_by) | size=1
[m.0c3n4l] node_type=Person name="Christopher Nolan"

Thought:
We already see the director node and its name.
Answer with that person and finish.

Action:
{"name":"Finish","args":{"final answer":"Christopher Nolan"}}
""".strip("\n"),
    """
### Example QA: Yo-Yo Ma → instrument

Question:
What instrument does Yo-Yo Ma play?

Thought:
Retrieve Yo-Yo Ma to ground the musician entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"Yo-Yo Ma"}}

Observation:
S0 := Retrieve("Yo-Yo Ma") | size=1
[m.0yym4] node_type=Person name="Yo-Yo Ma"
relations=[music.artist.instrument(1)]

Thought:
Follow music.artist.instrument forward to get the instrument.

Action:
{"name":"ForwardHop","args":{"src":["m.0yym4"],"rel":"music.artist.instrument","k":1}}

Observation:
S1 := ForwardHop(S0, music.artist.instrument) | size=1
[m.0cello] node_type=MusicalInstrument name="Cello"

Thought:
We already see the instrument node and its name.
Answer with that instrument and finish.

Action:
{"name":"Finish","args":{"final answer":"Cello"}}
""".strip("\n"),
    """
### Example QA: J. K. Rowling → book

Question:
Name one book written by J. K. Rowling.

Thought:
Retrieve J. K. Rowling to ground the author entity.

Action:
{"name":"RetrieveNode","args":{"keyword":"J. K. Rowling"}}

Observation:
S0 := Retrieve("J. K. Rowling") | size=1
[m.0jkrl] node_type=Person name="J. K. Rowling"
relations=[book.written_work.author(1)]

Thought:
Follow book.written_work.author in reverse to get a book she authored.

Action:
{"name":"ReverseHop","args":{"src":["m.0jkrl"],"rel":"book.written_work.author","k":1}}

Observation:
S1 := ReverseHop(S0, book.written_work.author) | size=1
[m.0hp1] node_type=Book name="Harry Potter and the Philosopher's Stone"

Thought:
We already see a book node and its name.
Answer with that book and finish.

Action:
{"name":"Finish","args":{"final answer":"Harry Potter and the Philosopher's Stone"}}
""".strip("\n"),
]
