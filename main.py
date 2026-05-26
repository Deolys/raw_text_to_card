"""
Raw‑text → flat card
===================

This repository solves the task *"сырой текст задания → плоская карточка"*.

The script receives a free‑form description of a learning task (e.g. a short sentence from a teacher)
and converts it into a validated `TaskCard` object using LangChain's structured
output facilities.

Requirements
------------

```bash
pip install -r requirements.txt
```

Example usage
-------------

```python
# In a REPL or a script
from main import parse_task

raw = """
Сдайте к пятнице mini-отчёт по LangChain: 2 страницы, упор на агентов. Оценка: за полноту и за пример кода.
"""

card = parse_task(raw)
print(card.model_dump(indent=2))
```

The result will be a Pydantic model instance containing:

* `title`
* `subject`
* `deadline_hint`
* `deliverable_type`
* `grading_hints`

which can be serialized to JSON or consumed by downstream code.
"""

import os
from typing import Any

from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser

# -----------------------------
# 1. Pydantic model definition
# -----------------------------

class TaskCard(BaseModel):
    """Flat representation of a learning task.

    The fields mirror the specification from the assignment -
    they simply capture the key information extracted from the raw text.
    """

    title: str = Field(..., description="Название задачи")
    subject: str = Field(..., description="Тема/Формат задачи")
    deadline_hint: str = Field(..., description="Краткое указание даты сдачи")
    deliverable_type: str = Field(
        ..., description="Тип сдачи: отчёт, код, презентация и т.д."
    )
    grading_hints: list[str] = Field(
        ..., description="Ключевые элементы оценки (строки)"
    )


# -----------------------------
# 2. LangChain components
# -----------------------------

# Environment values allow the user to override defaults.
OPENAI_URL = os.getenv("OPENAI_URL", "https://api.openai.com/v1")
OPENAI_KEY = os.getenv("OPENAI_KEY", "sk-...")  # placeholder – replace with a real key

# Initialise the LLM – the student usually tests locally, so the defaults
# point to OpenAI's API. Feel free to adjust the model name.
llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url=OPENAI_URL,
    api_key=OPENAI_KEY,
    temperature=0.2,
)

# Parser that enforces the Pydantic contract.
parser = PydanticOutputParser(pydantic_object=TaskCard)

# Prompt template that prepares the system‑prompt for the model.
# The instruction block is automatically inserted by `parser.get_format_instructions()`.
prompt = PromptTemplate(
    template="""
Вам дано задание в свободном виде. Выведите только
JSON‑строку с полями:
{format_instructions}

Вход:
"{input_text}"
""",
    input_variables=["input_text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# The chain: prompt → LLM → parser
chain = prompt | llm | parser


# -----------------------------
# 3. Public helper
# -----------------------------

def parse_task(raw_text: str) -> TaskCard:
    """Parse a raw task description and return a validated `TaskCard`.

    The function is deliberately simple – it just plugs the text into the chain.
    It raises `RuntimeError` if the model fails to provide a usable output.
    """

    result = chain.invoke({"input_text": raw_text})
    if not isinstance(result, TaskCard):
        raise RuntimeError("Output could not be parsed into a TaskCard")
    return result


# -----------------------------
# 4. CLI entry point (optional)
# -----------------------------

if __name__ == "__main__":
    import argparse
    import sys

    parser_cli = argparse.ArgumentParser(description="Parse a raw task description into a JSON card.")
    parser_cli.add_argument("-i", "--input", type=str, required=True, help="raw text to parse")
    args = parser_cli.parse_args()

    try:
        card = parse_task(args.input)
        print(card.model_json(indent=2))
    except Exception as e:
        sys.stderr.write(f"Error: {e}\n")
        sys.exit(1)
