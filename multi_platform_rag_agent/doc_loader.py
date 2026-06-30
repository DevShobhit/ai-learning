from langchain_community.document_loaders import DirectoryLoader, TextLoader


# Document Loader
def load_dir_md_docs(dir: str):
    """
    Loads nested .md docs from provided dir
    """
    loader = DirectoryLoader(
        dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},  # Handles unicode characters encodings
    )

    docs = loader.load()

    return docs
