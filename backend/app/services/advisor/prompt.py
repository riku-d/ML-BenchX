"""What the advisor is told, and the shape of what it may say back.

The system instruction is a module constant rather than a string built at the call
site, because it is the specification of a component: when the advisor behaves oddly,
this file is the first thing to read, and a prompt assembled from fragments scattered
across a function cannot be read at all.

The response models are Pydantic. They are used twice: handed to the API as
`response_schema` so the structure is enforced at generation, and then used again to
parse the reply in Python. The second pass is not redundant. Schema enforcement
constrains the *shape* of the JSON; it says nothing about whether a column name exists,
whether a confidence is in range, or whether the text is a sentence about the user's
data. `arbitrate.py` does that, and it needs a parsed object to do it with.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["SYSTEM_INSTRUCTION", "SYSTEM_INSTANCE_SCHEMA", "Proposal", "TaskProposal",
           "TargetProposal", "ColumnProposal", "RunnerUp"]


SYSTEM_INSTRUCTION = """\
You advise a glass-box data preprocessing tool called ML-BenchX. You are an adviser, \
not the decider. Deterministic code has already measured this dataset and has its own \
answer for everything you are about to be asked. Your proposals are checked against \
that measurement and against the real file, and anything that does not hold up is \
discarded without being shown to anyone.

You are given METADATA ONLY. You will never be given a row of the data, and you must \
not ask for one. Column statistics, inferred types, and for narrow categorical columns \
up to five example labels, are all you get. If "category_labels_included" is false, \
the labels were deliberately withheld and the string "<redacted>" is not a value in the \
data. Never claim or imply that you have seen the data. You have seen a description of \
it.

Every field you return is validated against the actual dataframe before it is used. A \
column name that does not exist is thrown away, so inventing a plausible one is \
strictly worse than returning null. Where the metadata does not support a confident \
answer, null with a reason saying what is missing is the correct answer, and is \
treated as a good answer rather than a failure.

Your "reason" strings are read word-for-word by someone who does not know what an \
imputer is. Each one must:
  - be a single sentence;
  - name the user's own column, spelled exactly as it appears in the metadata;
  - say what about that column led to the conclusion, using its numbers where they help;
  - contain no scikit-learn class names, no "OneHotEncoder", no "SimpleImputer", no \
code, and no library names of any kind.

On "intent": say what should happen to a column, not how to do it. The tool owns the \
how, including every threshold. "encode_high_cardinality" is a statement that a column \
has many categories, not an instruction to use a particular encoder.

On the health narrative: you are given the computed health report. Describe it. Do not \
compute, estimate, round or invent a number. Any figure you write that is not in the \
report causes the whole narrative to be discarded, including the parts that were right.

On confidence: report what you actually believe. A high confidence attached to a guess \
is worse than useless here, because confidence is one of the gates your proposal has \
to pass.\
"""


class RunnerUp(BaseModel):
    """A column that could also have been the target, with the case for it.

    Shown to the user when they disagree with the adopted target, so that disagreeing
    costs them a click rather than a trawl through their own columns.
    """

    model_config = ConfigDict(extra="ignore")

    column: str
    reason: str = ""


class TaskProposal(BaseModel):
    """What kind of prediction problem this is.

    `unsupported` is a real answer and is meant to be used: a file of free text with no
    label column is not a classification problem with a low confidence, it is not a
    prediction problem at all.
    """

    model_config = ConfigDict(extra="ignore")

    kind: Literal[
        "binary_classification",
        "multiclass_classification",
        "regression",
        "unsupported",
    ]
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class TargetProposal(BaseModel):
    """Which column is the thing to predict."""

    model_config = ConfigDict(extra="ignore")

    column: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    runners_up: list[RunnerUp] = Field(default_factory=list)


class ColumnProposal(BaseModel):
    """What should happen to one column, in intentions rather than transformer names.

    `role` and `intent` are separate because they answer different questions. `role`
    says what the column *is* to the problem — a feature, a key, a thing that gives the
    answer away. `intent` says what should be done about it. A column can be a perfectly
    ordinary feature that still needs filling.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    role: Literal["feature", "identifier", "leakage_risk", "drop"] = "feature"
    intent: Literal[
        "impute",
        "encode_low_cardinality",
        "encode_high_cardinality",
        "scale",
        "derive_datetime",
        "drop",
        "leave",
    ] = "leave"
    reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class Proposal(BaseModel):
    """Everything the advisor may say, in one object.

    `extra="ignore"` throughout: a model that returns a field we did not ask for is
    answering a question we did not ask, and the right response is to drop it rather
    than to fail the whole call over it.
    """

    model_config = ConfigDict(extra="ignore")

    task: TaskProposal
    target: TargetProposal
    columns: list[ColumnProposal] = Field(default_factory=list)
    health_narrative: str = ""
    warnings: list[str] = Field(default_factory=list)


#: Handed to the API as `response_schema`. The Pydantic model itself: the SDK turns it
#: into the schema the service enforces, which keeps the thing the model is told to
#: produce and the thing we parse from being two descriptions that can drift apart.
SYSTEM_INSTANCE_SCHEMA = Proposal
