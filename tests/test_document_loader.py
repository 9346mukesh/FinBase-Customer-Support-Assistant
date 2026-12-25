
import json

from app.services.document_loader import load_all_pdfs


def test_document_loading():
    """Verify PDF loading and print the first extracted document."""

    documents = load_all_pdfs()

    # Verify that documents were successfully loaded.
    assert documents, "No documents were loaded."

    first_document = documents[0]

    # Format the LangChain Document into the expected JSON structure.
    result = {
        "text": first_document.page_content,
        "metadata": {
            "source": first_document.metadata["source"],
            "page": first_document.metadata["page"],
            "category": first_document.metadata["category"],
        },
    }

    print("\nFirst document:")
    print(json.dumps(result, indent=4, ensure_ascii=False))

    # Basic document validation.
    assert result["text"].strip()
    assert result["metadata"]["source"]
    assert result["metadata"]["page"] >= 1
    assert result["metadata"]["category"]

    # Verify the complete dataset.
    assert len(documents) == 258

    assert all(
        document.page_content.strip()
        for document in documents
    )

    assert all(
        document.metadata.get("source")
        and document.metadata.get("page")
        and document.metadata.get("category")
        for document in documents
    )