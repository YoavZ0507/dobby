import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.request import Request

from coding_assistant.cli import main
from coding_assistant.workspace import Workspace


class DocumentCliTests(unittest.TestCase):
    def test_reports_search_not_started_when_model_skips_both_tool_calls(self) -> None:
        """Simulate a greeting followed by a document search without tool calls.
        Verify Dobby discards the guessed answer and makes exactly one retry.
        """
        with (
            TemporaryDirectory() as directory,
            patch.object(sys, "argv", ["dobby", "docs", "--local", "--workspace", directory]),
            patch("coding_assistant.document_cli.OllamaClient") as ollama,
            patch("builtins.input", side_effect=["hey", "Find me a document about algoritems", "/exit"]),
            patch.object(Workspace, "list_files") as list_files,
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()) as stderr,
        ):
            chat = ollama.return_value.chat
            chat.return_value = {"role": "assistant", "content": "No files were found."}
            self.assertEqual(main(), 0)
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(stdout.getvalue().count("Dobby: Hi! What can I help you with?"), 2)
            self.assertNotIn("No files were found", stdout.getvalue())
            self.assertIn("I couldn't start the search", stderr.getvalue())
            list_files.assert_not_called()

    def test_local_dobby_chats_and_resolves_a_numbered_file(self) -> None:
        """Open Dobby in local mode and simulate three English chat messages.
        Check numbered references use the actual file and unsupported actions get a reply.
        """
        with TemporaryDirectory() as directory:
            home = Path(directory)
            high = home / "high"
            low = home / "low"
            high.mkdir()
            low.mkdir()
            (high / "notes.md").write_text("Algorithms notes.\n", encoding="utf-8")
            second = low / "notes.md"
            second.write_text("Algorithms notes on Dijkstra.\n", encoding="utf-8")
            settings = home / ".config" / "dobby" / "search.json"
            settings.parent.mkdir(parents=True)
            settings.write_text(json.dumps({"folders": ["high", "missing", "low"]}), encoding="utf-8")

            def respond(messages: list[dict], tools: tuple[dict, ...]) -> dict:
                """Script tool requests and check the resulting conversation context.
                Use real document search against the two fixture files.
                """
                last = messages[-1]
                if last["role"] == "tool":
                    result = json.loads(last["content"])
                    if last["tool_name"] == "find_documents":
                        self.assertEqual(result["files_found"], 2)
                        self.assertEqual([item["number"] for item in result["sample"]], [1, 2])
                        return {"role": "assistant", "content": "I found two files."}
                    self.assertEqual(result["path"], "notes.md")
                    self.assertEqual(result["matches_found"], 1)
                    self.assertIn("Dijkstra", result["sample"][0]["excerpt"])
                    return {"role": "assistant", "content": "Dijkstra is on line 1."}
                question = last["content"]
                if question == "Email it to my class.":
                    self.assertIn("outside the available tools", messages[0]["content"])
                    self.assertIn("Dijkstra is on line 1.", [message["content"] for message in messages])
                    return {"role": "assistant", "content": "I can't send email."}
                if question == "Find my algorithms notes.":
                    if "Your last response did not call a search tool" not in messages[0]["content"]:
                        return {"role": "assistant", "content": "No files were found."}
                    name = "find_documents"
                    arguments = {"query": "Algorithms"}
                else:
                    self.assertIn("Files in the latest numbered list: 2", messages[0]["content"])
                    self.assertIn("result_number", tools[1]["function"]["parameters"]["properties"])
                    name = "find_in_document"
                    arguments = {"query": "Dijkstra", "result_number": 2}
                return {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
                }

            with (
                patch.object(sys, "argv", ["dobby", "docs", "--local"]),
                patch("coding_assistant.document_cli.Path.home", return_value=home),
                patch("coding_assistant.document_cli.OllamaClient") as ollama,
                patch("builtins.input", side_effect=[
                    "Find my algorithms notes.", "Find Dijkstra in the second file.",
                    "Email it to my class.", "/exit",
                ]) as read,
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()) as stderr,
            ):
                ollama.return_value.chat.side_effect = respond
                ollama.return_value.embed.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
                self.assertEqual(main(), 0)

        read.assert_called_with("You > ")
        self.assertEqual(ollama.return_value.chat.call_count, 6)
        output = stdout.getvalue()
        self.assertIn("DOBBY", output)
        self.assertIn("Dobby: Hi! What can I help you with?", output)
        self.assertIn("1. notes.md", output)
        self.assertIn("2. notes.md", output)
        self.assertIn(second.resolve().as_uri(), output)
        self.assertIn(f"Skipped {home / 'missing'}", stderr.getvalue())
        self.assertIn("Dobby: Dijkstra is on line 1.", output)
        self.assertIn("Dobby: I can't send email.", output)
        self.assertNotIn("No files were found.", output)
        self.assertNotIn("No document search results were retrieved.", output)

    def test_exact_filename_stops_before_lower_priority_folder(self) -> None:
        """Request one named file that exists in both search folders.
        Verify the highest-priority match stops the lower-priority scan.
        """
        with TemporaryDirectory() as directory:
            home = Path(directory)
            high = home / "high"
            low = home / "low"
            for root in (high, low):
                root.mkdir()
                (root / "notes.md").touch()
            argv = ["dobby", "docs", "--local", "Find my notes.md file."]
            with (
                patch.object(sys, "argv", argv),
                patch("coding_assistant.document_cli.search_folders", return_value=(high, low)),
                patch("coding_assistant.document_cli.OllamaClient") as ollama,
                patch.object(Workspace, "list_files", autospec=True, return_value=["notes.md"]) as files,
                redirect_stdout(StringIO()) as stdout,
            ):
                ollama.return_value.chat.side_effect = [
                    {"role": "assistant", "tool_calls": [{"function": {
                        "name": "find_documents", "arguments": {"query": "notes.md", "exact_filename": True},
                    }}]},
                    {"role": "assistant", "content": "I found your file."},
                ]
                self.assertEqual(main(), 0)
                self.assertEqual(files.call_count, 1)
                self.assertEqual(files.call_args.args[0].root, high.resolve())
                ollama.return_value.embed.assert_not_called()
            self.assertIn((high.resolve() / "notes.md").as_uri(), stdout.getvalue())
            self.assertNotIn((low.resolve() / "notes.md").as_uri(), stdout.getvalue())

    def test_bare_dobby_uses_openrouter_and_returns_local_results_with_matching_tool_id(self) -> None:
        """Launch without flags and use mocked OpenRouter HTTP and local embeddings.
        Verify the selected model receives the result of its own tool call.
        """
        reasoning = [{"type": "reasoning.text", "text": "Find the relevant passage."}]

        def complete(request: Request, *, timeout: float) -> BytesIO:
            """Answer two requests in the OpenRouter chat completion format.
            Check that Dobby forwards the local excerpt and conversation metadata.
            """
            self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "nvidia/nemotron-3.5-lightning:free")
            self.assertEqual(
                {tool["function"]["name"] for tool in payload["tools"]},
                {"find_documents", "find_in_document"},
            )
            last = payload["messages"][-1]
            message = {"role": "assistant"}
            if last["role"] == "user":
                message["reasoning_details"] = reasoning
                message["tool_calls"] = [{
                    "id": "lookup-1",
                    "type": "function",
                    "function": {
                        "name": "find_in_document",
                        "arguments": json.dumps({"path": "notes.md", "query": "Shortest paths"}),
                    },
                }]
            else:
                self.assertEqual(last["role"], "tool")
                self.assertEqual(last["tool_call_id"], "lookup-1")
                assistant = payload["messages"][-2]
                self.assertEqual(assistant["tool_calls"][0]["id"], "lookup-1")
                self.assertEqual(assistant["reasoning_details"], reasoning)
                result = json.loads(last["content"])
                self.assertEqual(result["path"], "notes.md")
                self.assertIn("Shortest paths use edge weights.", result["sample"][0]["excerpt"])
                message["content"] = "A matching passage is on line 1."
            return BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

        with TemporaryDirectory() as directory:
            document = Path(directory) / "notes.md"
            document.write_text("Shortest paths use edge weights.\n", encoding="utf-8")
            with (
                patch.object(sys, "argv", ["dobby"]),
                patch("coding_assistant.document_cli.search_folders", return_value=(Path(directory),)),
                patch("builtins.input", side_effect=["Where are shortest paths discussed?", "/exit"]),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=complete) as router,
                patch("coding_assistant.document_cli.OllamaClient") as ollama,
                redirect_stdout(StringIO()) as stdout,
            ):
                ollama.return_value.embed.return_value = [[1.0, 0.0]]
                self.assertEqual(main(), 0)
                self.assertEqual(router.call_count, 2)
                ollama.return_value.embed.assert_called()
                ollama.return_value.chat.assert_not_called()
            self.assertIn("A matching passage is on line 1.", stdout.getvalue())
            self.assertIn("OpenRouter receives your questions", stdout.getvalue())
            self.assertIn(document.resolve().as_uri(), stdout.getvalue())

    def test_reports_folder_permission_error_without_speculation(self) -> None:
        """Deny the workspace scan after a native folder-search tool call.
        Show the tool's filesystem error and suppress the model's guessed explanation.
        """
        with TemporaryDirectory() as directory:
            argv = ["dobby", "docs", "--local", "--workspace", directory, "Find financial documents."]
            responses = [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "find_documents", "arguments": {"query": "finance"}}}
                    ],
                },
                {"role": "assistant", "content": "The server returned HTTP 403."},
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("coding_assistant.document_cli.OllamaClient") as ollama,
                patch(
                    "coding_assistant.document_folder.Workspace.list_files",
                    side_effect=RuntimeError("rg: ./: Operation not permitted (os error 1)"),
                ),
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()) as stderr,
            ):
                ollama.return_value.chat.side_effect = responses
                self.assertEqual(main(), 1)
                ollama.return_value.embed.assert_not_called()

            self.assertEqual(stdout.getvalue(), "")
            self.assertIn(f"Cannot scan {Path(directory).resolve()}", stderr.getvalue())
            self.assertIn("Operation not permitted", stderr.getvalue())
            self.assertNotIn("403", stderr.getvalue())

    def test_routes_folder_and_selected_document_questions_through_local_ollama(self) -> None:
        """Run an interactive docs session with mocked Ollama HTTP responses.
        Verify both tool routes, local transport, source links and line locations.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "algorithms.md").write_text("# סיבוכיות\nBig O\n", encoding="utf-8")
            (root / "notes.md").write_text("# מחלות\nאלצהיימר היא מחלה.\n", encoding="utf-8")
            requested_tools: list[str] = []

            def connect(host: str, port: int, *, timeout: float) -> Mock:
                """Build one fake connection for an expected loopback request.
                Serve embedding vectors or scripted tool-calling chat messages.
                """
                self.assertEqual((host, port), ("127.0.0.1", 11434))
                connection = Mock()
                response = connection.getresponse.return_value
                response.status = 200

                def request(method: str, endpoint: str, *, body: bytes, headers: dict) -> None:
                    """Return a response matching the incoming Ollama payload.
                    Check the chat model calls a document tool and reads its real output.
                    """
                    self.assertEqual(method, "POST")
                    self.assertEqual(headers["Content-Type"], "application/json")
                    data = json.loads(body)
                    if endpoint == "/api/embed":
                        self.assertEqual(data["model"], "embeddinggemma-2:270m")
                        vectors = [
                            [1.0, 0.0] if "סיבוכיות" in text else [0.0, 1.0]
                            for text in data["input"]
                        ]
                        result = {"embeddings": vectors}
                    else:
                        self.assertEqual(endpoint, "/api/chat")
                        self.assertEqual(data["model"], "qwen3:0.6b")
                        self.assertEqual(
                            {tool["function"]["name"] for tool in data["tools"]},
                            {"find_documents", "find_in_document"},
                        )
                        self.assertIn("Selected document: notes.md", data["messages"][0]["content"])
                        last = data["messages"][-1]
                        if last["role"] == "user":
                            if "סיבוכיות" in last["content"]:
                                name, query = "find_documents", "סיבוכיות"
                            else:
                                name, query = "find_in_document", "אלצהיימר"
                            requested_tools.append(name)
                            message = {
                                "role": "assistant",
                                "tool_calls": [{"function": {"name": name, "arguments": {"query": query}}}],
                            }
                        else:
                            self.assertEqual(last["role"], "tool")
                            self.assertEqual(last["tool_name"], requested_tools[-1])
                            found = json.loads(last["content"])
                            if last["tool_name"] == "find_documents":
                                self.assertEqual(found["files_found"], 1)
                                self.assertEqual(found["sample"][0]["path"], "algorithms.md")
                            else:
                                self.assertEqual(found["path"], "notes.md")
                                self.assertEqual(found["sample"][0]["start_line"], 2)
                            message = {"role": "assistant", "content": "נמצא מקור מתאים."}
                        result = {"message": message}
                    response.read.return_value = json.dumps(result).encode("utf-8")

                connection.request.side_effect = request
                return connection

            argv = ["dobby", "docs", "--local", "--workspace", directory, "--document", "notes.md"]
            with (
                patch.object(sys, "argv", argv),
                patch("builtins.input", side_effect=[
                    "תמצא קבצים על סיבוכיות", "תמצא אלצהיימר במסמך הזה", "/exit",
                ]),
                patch("coding_assistant.ollama_client.HTTPConnection", side_effect=connect),
                patch("coding_assistant.document_cli.OpenRouterClient") as router,
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()) as stderr,
            ):
                self.assertEqual(main(), 0)

            self.assertEqual(requested_tools, ["find_documents", "find_in_document"])
            router.assert_not_called()
            output = stdout.getvalue()
            self.assertIn("Files found: 1", output)
            self.assertIn((root.resolve() / "algorithms.md").as_uri(), output)
            self.assertIn((root.resolve() / "notes.md").as_uri(), output)
            self.assertIn("lines 2–2 [exact] # מחלות אלצהיימר היא מחלה.", output)
            self.assertEqual(stderr.getvalue(), "")
