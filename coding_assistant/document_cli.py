"""Terminal interface for Dobby's local document assistant."""

import argparse
import os
import re
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from .document_chat import DocumentChat, DocumentReply, openrouter_document_chat
from .document_folder import FolderSearchResult
from .document_search import DocumentMatch
from .document_settings import search_folders
from .ollama_client import DEFAULT_CHAT_MODEL, OllamaClient
from .openrouter_client import DEFAULT_OPENROUTER_MODEL, OpenRouterClient
from .workspace import Workspace

_OPENROUTER_NOTICE = "OpenRouter receives your questions, file names and selected excerpts."
_PORTRAIT = r'''
        .-""""-.
   __  /        \  __
  /  \/  O    O  \/  \
  \   |     >    |   /
   \__\   '---'  /__/
       '._    _.'
       /  '~~'  \
           DOBBY
'''.strip("\n")


def _terminal_text(value: str) -> str:
    """Keep plain text safe for terminals when displaying document contents.
    Strip control codes while preserving line breaks and tabs.
    """
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", value)


def _link(path: str, uri: str) -> str:
    """Format a local file link for terminals that support hyperlinks.
    Leave the URI visible in redirected output or basic terminals.
    """
    label = _terminal_text(path)
    if sys.stdout.isatty():
        return f"\x1b]8;;{uri}\x1b\\{label}\x1b]8;;\x1b\\"
    return f"{label} ({uri})"


def _print_match(match: DocumentMatch) -> None:
    """Print a short excerpt beside its exact source location.
    Distinguish exact terms from related semantic passages.
    """
    location = (
        f"page {match.page}" if match.page is not None
        else f"lines {match.start_line}–{match.end_line}"
    )
    kind = "exact" if match.similarity is None else f"similarity {match.similarity:.2f}"
    excerpt = " ".join(_terminal_text(match.excerpt).split())
    print(f"  {location} [{kind}] {excerpt}")


def _print_reply(reply: DocumentReply, *, interactive: bool = False) -> None:
    """Show the model summary and the actual links returned by the tools.
    Include source coverage gaps and errors when they occur.
    """
    if reply.answer:
        prefix = "Dobby: " if interactive else ""
        print(f"{prefix}{_terminal_text(reply.answer)}")
    if not reply.sources and not reply.errors:
        if not interactive:
            print("No document search results were retrieved.")
        elif not reply.answer:
            print("Dobby: I couldn't get an answer. Try rephrasing your request.")
    number = 0
    for location, source in reply.sources:
        if isinstance(source, FolderSearchResult):
            print(f"\nFiles found: {len(source.documents)} of {source.documents_examined} examined")
            print(f"Folder: {_terminal_text(str(location.root))}")
            if source.filenames_only:
                print("Searched file names.")
            for document in source.documents:
                number += 1
                print(f"{number}. {_link(document.path, document.file_uri)}")
                if document.name_match:
                    print("  File name matched.")
                if document.matches:
                    _print_match(document.matches[0])
            for issue in source.issues:
                pages = f" ({', '.join(map(str, issue.pages))})" if issue.pages else ""
                print(f"  Coverage: {_terminal_text(issue.path)} — {_terminal_text(issue.reason)}{pages}")
        else:
            print(f"\n{_link(source.path, (location.root / source.path).as_uri())}")
            print(f"Passages found: {len(source.matches)}")
            for match in source.matches:
                _print_match(match)
            if source.pages_without_text:
                pages = ", ".join(map(str, source.pages_without_text))
                print(f"  Coverage: pages without searchable text: {pages}")
    for error in reply.errors:
        print(f"dobby docs: {_terminal_text(error)}", file=sys.stderr)


def _open_document_chat(args: argparse.Namespace) -> tuple[DocumentChat, tuple[Path, ...], str]:
    """Resolve the document folders and select their chat backend.
    Return the session and the folder and model labels used at startup.
    """
    folders = (args.workspace,) if args.workspace is not None else search_folders(Path.home())
    workspaces: dict[Path, Workspace] = {}
    for folder in folders:
        try:
            workspace = Workspace(folder)
        except (OSError, RuntimeError, ValueError) as error:
            if args.workspace is not None:
                raise
            print(f"dobby docs: Skipped {_terminal_text(str(folder))}: {_terminal_text(str(error))}", file=sys.stderr)
        else:
            workspaces.setdefault(workspace.root, workspace)
    if not workspaces:
        raise ValueError("No search folders are available. Check ~/.config/dobby/search.json or use --workspace.")
    if args.local:
        model_label = f"{DEFAULT_CHAT_MODEL} (local Ollama)"
        chat_client = OllamaClient(DEFAULT_CHAT_MODEL, timeout=120).chat
    else:
        model_id = args.openrouter_model.strip()
        model_label = f"{model_id} (OpenRouter)"
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key.strip():
            raise ValueError("Set OPENROUTER_API_KEY for document chat, or run dobby docs --local.")
        chat_client = partial(openrouter_document_chat, client=OpenRouterClient(api_key), model_id=model_id)
    chat = DocumentChat(tuple(workspaces.values()), chat_client, OllamaClient().embed, document=args.document)
    return chat, tuple(workspaces), model_label


def run_docs(arguments: list[str], *, code_mode: Callable[[str], bool] | None = None) -> int:
    """Run a single question or an interactive conversation about local files.
    Use OpenRouter by default for chat and Ollama for local embeddings.
    """
    parser = argparse.ArgumentParser(prog="dobby docs", description="Search local documents.")
    parser.add_argument(
        "--workspace", type=Path, help="Search only this folder instead of the configured folders.",
    )
    parser.add_argument("--document", help="Select a workspace document for follow-up questions.")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--openrouter-model",
        default=DEFAULT_OPENROUTER_MODEL,
        help=f"OpenRouter chat model (default: %(default)s). {_OPENROUTER_NOTICE}",
    )
    model_source.add_argument("--local", action="store_true", help="Use Ollama for chat and embeddings.")
    parser.add_argument("question", nargs="?", help="Ask one question. Omit to open a chat.")
    args = parser.parse_args(arguments)
    if not args.local and not args.openrouter_model.strip():
        parser.error("--openrouter-model requires a nonblank model ID")
    try:
        chat = None
        document_error = ""
        try:
            chat, roots, model_label = _open_document_chat(args)
        except (OSError, RuntimeError, ValueError) as error:
            if code_mode is None or args.question is not None:
                raise
            document_error = _terminal_text(str(error))
        if args.question is not None:
            reply = chat.ask(args.question)
            _print_reply(reply)
            return int(bool(reply.errors and not reply.sources))
        print(_PORTRAIT)
        if chat is not None:
            print("Search folders (in order)")
            for number, root in enumerate(roots, start=1):
                print(f"  {number}. {_terminal_text(str(root))}")
            print(f"Model: {_terminal_text(model_label)}")
            if not args.local:
                print(_OPENROUTER_NOTICE)
        else:
            print(f"Documents unavailable: {document_error}")
        if code_mode is not None:
            print("Type /code to enter code mode.")
        print("Type /exit to quit.")
        print("\nDobby: Hi! What can I help you with?")
        while True:
            question = input("You > ").strip()
            if question == "/exit":
                return 0
            command, _, request = question.partition(" ")
            if command == "/code" and code_mode is not None:
                if code_mode(request.strip()):
                    return 0
                print("Document mode. Type /code to return to code mode.")
                continue
            if question:
                if chat is None:
                    print(f"Documents unavailable: {document_error}", file=sys.stderr)
                    continue
                try:
                    _print_reply(chat.ask(question), interactive=True)
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    print(f"dobby docs: {_terminal_text(str(error))}", file=sys.stderr)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"dobby docs: {_terminal_text(str(error))}", file=sys.stderr)
        return 1
