"""Result types such as Answer and Source."""

from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Source:
    """A chunk that was given to the model.

    Attributes:
        file: Name of the PDF.
        page: 1-based page number in that PDF.
        text: Full text of the chunk. It comes from the PDF and is untrusted.
        score: Cosine similarity to the question, -1 to 1 (higher is closer).
    """

    file: str
    page: int
    text: str
    score: float


@dataclass(frozen=True)
class Answer:
    """Result of a question.

    Attributes:
        text: The model's reply, or the fixed "I don't know" sentence.
        sources: The chunks the model was given, best first. Empty when the model
            was not called. They are not proof that the reply is correct.
    """

    text: str
    sources: list[Source]


@dataclass(frozen=True)
class AddResult:
    """What ``add`` did with one file.

    Attributes:
        file: Name of the file that was passed in.
        status: ``added``, ``replaced`` (an older version with the same name was
            removed) or ``skipped`` (identical content is already indexed).
        n_chunks: Number of chunks indexed for this content.
        indexed_as: Name the content is indexed under. It differs from ``file``
            when identical content was already added under another name.
    """

    file: str
    status: Literal["added", "replaced", "skipped"]
    n_chunks: int
    indexed_as: str


class AnswerStream:
    """A streamed answer: iterate it once for the text pieces.

    Attributes:
        sources: The chunks given to the model, best first. Known before the first
            piece of text; empty when the model is not called.
    """

    def __init__(self, sources: Sequence[Source], pieces: Generator[str]) -> None:
        """Wrap the pieces of a running answer."""
        self.sources = list(sources)
        self._pieces = pieces
        self._used = False

    def __iter__(self) -> Iterator[str]:
        """Return the text pieces.

        Raises:
            RuntimeError: The stream was already iterated.
        """
        if self._used:
            raise RuntimeError("an AnswerStream can only be iterated once")
        self._used = True
        return self._pieces

    def close(self) -> None:
        """Stop the answer early and release the underlying run."""
        self._used = True
        self._pieces.close()
