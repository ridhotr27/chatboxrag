import chatboxrag


def test_package_imports_and_has_version() -> None:
    assert isinstance(chatboxrag.__version__, str)
    assert chatboxrag.__version__


def test_exceptions_are_exported_with_common_base() -> None:
    errors = [getattr(chatboxrag, name) for name in chatboxrag.__all__ if name.endswith("Error")]
    assert len(errors) == 16
    assert all(issubclass(error, chatboxrag.ChatboxRAGError) for error in errors)
    assert issubclass(chatboxrag.EncryptedPDFError, chatboxrag.EmptyPDFError)


def test_result_types_are_exported() -> None:
    public = {
        "AddResult",
        "ConfigChange",
        "IndexSummary",
        "SavedDocument",
        "inspect_index",
        "DocumentSummary",
        "Recommendation",
        "Answer",
        "AnswerStream",
        "ChatboxRAG",
        "PROMPT_PRESETS",
        "RAGConfig",
        "Source",
        "CHUNKERS",
        "Chunker",
        "ChunkSettings",
        "Page",
        "TextChunk",
        "register_chunker",
        "Route",
        "SessionInfo",
        "Turn",
        "TurnSource",
        "TableResult",
    }
    assert public <= set(chatboxrag.__all__)
    source = chatboxrag.Source(file="a.pdf", page=1, text="t", score=0.5)
    assert chatboxrag.Answer(text="x", sources=[source]).sources[0].page == 1
    assert source.page_end == 1  # defaults to page
    assert chatboxrag.Source("a.pdf", 1, "t", 0.5, page_end=2).page_end == 2
