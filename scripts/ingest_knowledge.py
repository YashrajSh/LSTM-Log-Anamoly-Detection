from src.log_anomaly.config import get_settings
from src.log_anomaly.rag import KnowledgeBase


def main() -> None:
    settings = get_settings()
    kb = KnowledgeBase(settings)
    count = kb.rebuild_index()
    print({"indexed_documents": count})


if __name__ == "__main__":
    main()
