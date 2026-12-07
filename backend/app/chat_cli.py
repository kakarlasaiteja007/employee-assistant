from uuid import uuid4

from .rag.chat_chain import get_chat_chain


def main() -> None:
    chat = get_chat_chain()
    thread_id = str(uuid4())
    print("Employee policy chat. Enter /summary or /quit.")

    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            print()
            return

        if question.casefold() in {"/quit", "/exit"}:
            return
        if not question:
            continue
        if question.casefold() == "/summary":
            print(chat.get_summary(thread_id) or "No summary has been created yet.")
            continue

        result = chat.invoke(
            {"question": question},
            config={"configurable": {"thread_id": thread_id}},
        )
        print(f"\nAssistant: {result['answer']}\n")
        if result["sources"]:
            labels = [
                f"{source['source']} (page {source['page']})"
                if source["page"] is not None
                else source["source"]
                for source in result["sources"]
            ]
            print(f"Sources: {', '.join(labels)}")


if __name__ == "__main__":
    main()
