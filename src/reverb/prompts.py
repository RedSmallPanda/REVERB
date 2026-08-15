_ADD_COMMON = """You are an Instruction Rewriting Expert. You need to rewrite #Given Instruction# based on #Rewriting Requirement#, in order to obtain a #Rewritten Instruction#.
Basically, #Rewritten Instruction# should adhere to the following guidelines:
1. Your rewriting cannot omit the non-text parts such as the table and code in #Given Instruction#.
2. #Rewritten Instruction# must be reasonable and must be understood and responded to by humans.
3. You should try your best not to make the #Rewritten Instruction# become verbose. #Rewritten Instruction# can only add 10 to 20 words into #Given Instruction#.
#Given Instruction#
{instruction}
#Rewriting Requirement#
{requirement}
Please output in JSON format with the fields 'modified_instruction' for the modified instruction and 'added_constraint' for the added constraint. Output the JSON object only."""

ADD_REQUIREMENTS = {
    "Content_open": (
        "Please add one proper content constraint to the #Given Instruction#. "
        "The content constraints include but are not limited to:\n"
        "1. Add a Subtask or Another Related Question.\n"
        "2. Narrow Down the Topic: Instead of a general theme or topic, provide a more specific subset.\n"
        "3. Set a Higher Standard: Raise the bar for what's considered acceptable or successful.\n"
        "4. Limit Resources: Restrict the number or type of resources someone can use.\n"
        "5. Introduce Specific Criteria: Mandate particular components or features that must be included.\n"
        "6. Specifying Sequence: Dictate the order in which certain steps or actions should be taken."
    ),
    "Content_language": (
        "Please add one proper content constraint to the #Given Instruction#. "
        "The content constraints include but are not limited to:\n"
        "1. Specify Language Complexity: Determine whether the text should use simple, intermediate, or advanced language.\n"
        "2. Restrict Vocabulary: Include or exclude specific words or phrases, or limit the range of vocabulary."
    ),
    "Situation_suggest": (
        "Please add one proper situation constraint to the #Given Instruction#: "
        "describe a specific situation, audience, or circumstance under which the response "
        "should be produced (e.g. advising a particular kind of person, reacting to a "
        "specific scenario, or addressing a certain context)."
    ),
    "Situation_role": (
        "Please add one proper role-play constraint to the #Given Instruction#: "
        "require the response to be written from the perspective of a specific role, "
        "profession, or persona."
    ),
    "Style": (
        "Please add one proper style constraint to the #Given Instruction#. "
        "The style constraints include but are not limited to:\n"
        "1. Tone: formal, informal, empathetic, critical, humorous, serious, etc.\n"
        "2. Emotional coloring: positive, optimistic, cautious, skeptical, sad, etc.\n"
        "3. Writing style: concise, detailed, academic, conversational, persuasive, etc."
    ),
}


def render_add_constraint(instruction: str, category: str) -> str:
    return _ADD_COMMON.format(
        instruction=instruction, requirement=ADD_REQUIREMENTS[category]
    )


FLIP_CONSTRAINT = """You are an Instruction Rewriting Expert. The #Given Instruction# below contains several constraints. Your task is to rewrite EXACTLY ONE target constraint into a constraint with the OPPOSITE meaning, and leave every other part of the instruction untouched.

Requirements for the opposite constraint:
1. It must be a genuine semantic opposite of the target constraint — not a paraphrase, not a vague negation like "do not X" (prefer stating what SHOULD hold instead), and not a synonym.
2. It must remain compatible with the rest of the instruction: it must not contradict any other constraint and must keep the base task achievable.
3. Keep the wording style and length similar to the target constraint.

#Given Instruction#
{instruction}

#Target Constraint#
{constraint}

Please output in JSON format with the fields:
- 'flipped_constraint': the opposite-meaning constraint text
- 'modified_instruction': the full instruction with ONLY the target constraint replaced by the flipped constraint
- 'is_valid_opposite': true/false — your own check that the flip is a genuine opposite and conflict-free
- 'note': one short remark if is_valid_opposite is false, else ""
Output the JSON object only."""


JUDGE_DIFF = """Below are two responses, A and B, produced for two instructions that differ in exactly one constraint. You are NOT shown the instructions.

The differing constraint is a SOFT constraint of one of these kinds:
- content: involves restrictions on the scope or depth of the response (what must be covered, focused on, or included);
- style: limits the manner of expression (tone, emotional coloring, language complexity, writing style);
- situation: refers to background limitations (the audience, persona, or scenario the response is tailored to).

Compare the two responses. In AT MOST ONE sentence, state the constraint that Response A follows which differs from Response B (describe A relative to B).

Response A:
{response_a}

Response B:
{response_b}

Your one-sentence answer:"""


MATCH_CANDIDATE = """A difference between two responses (A vs B) was described as:

"{description}"

Which of the following candidate constraints does this description correspond to? The description states what held in Response A as opposed to Response B; a candidate matches if Response A following THAT constraint (while Response B does not) would explain the described difference.

{options}

Answer with the single letter of the best-matching option, or the letter of "None of the above" if none matches. Answer with the letter only."""

NONE_OPTION = "None of the above"
