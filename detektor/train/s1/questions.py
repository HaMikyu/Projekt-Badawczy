ESSAY_Q = {
    "ai_generated": {
        "type": "noul",
        "instructions": "Was this student essay written by an AI model rather than by a human student?",
        "criteria": {
            "true": "generic thesis, formulaic paragraph template, evenly polished sentences, few concrete personal details, "
                    "repeated transitions like furthermore/moreover",
            "false": "uneven sentence rhythm, specific examples or local details, occasional awkward phrasing, "
                     "identifiable student voice",
        },
    },
    "origin": {
        "type": "choice",
        "instructions": "Who most likely produced this essay?",
        "criteria": {
            "human": "a human student wrote it",
            "ai": "an AI language model generated it",
        },
    },
}

QUESTION_IDS = ["ai_generated", "origin"]
