import json
import unittest
from unittest.mock import patch

from coding_assistant.ollama_client import OllamaClient, OllamaError, _read_embeddings


class OllamaClientTests(unittest.TestCase):
    def test_embed_posts_a_local_batch_and_reports_request_errors(self) -> None:
        """Exercise single and batch requests with a fake Ollama connection.
        Check request order, endpoint, model ID and transport diagnostics.
        """
        client = OllamaClient(timeout=5)
        with patch("coding_assistant.ollama_client.HTTPConnection") as connect:
            self.assertEqual(client.embed([]), [])
            connect.assert_not_called()

        for texts, vectors in (
            (["find conversion code"], [[0.25, 0.75]]),
            (["def first(): pass", "def second(): pass"], [[0, 1], [1, 0]]),
        ):
            with self.subTest(texts=texts), patch(
                "coding_assistant.ollama_client.HTTPConnection"
            ) as connect:
                connection = connect.return_value
                response = connection.getresponse.return_value
                response.status = 200
                response.read.return_value = json.dumps({"embeddings": vectors}).encode()

                self.assertEqual(client.embed(texts), vectors)

                connect.assert_called_once_with("127.0.0.1", 11434, timeout=5)
                request = connection.request
                self.assertEqual(request.call_args.args, ("POST", "/api/embed"))
                self.assertEqual(
                    json.loads(request.call_args.kwargs["body"]),
                    {"model": "embeddinggemma-2:270m", "input": texts},
                )
                connection.close.assert_called_once_with()

        for failure, status, body, message in (
            (ConnectionRefusedError(), 200, b"", "local Ollama"),
            (TimeoutError(), 200, b"", "timed out"),
            (None, 404, b"", "HTTP 404"),
            (None, 200, b"broken JSON", "invalid JSON"),
            (None, 200, b'{"embeddings":[]}', "0 vectors for 1 texts"),
        ):
            with self.subTest(message=message), patch(
                "coding_assistant.ollama_client.HTTPConnection"
            ) as connect:
                connection = connect.return_value
                connection.request.side_effect = failure
                response = connection.getresponse.return_value
                response.status = status
                response.read.return_value = body

                with self.assertRaisesRegex(OllamaError, message):
                    client.embed(["find conversion code"])
                connection.close.assert_called_once_with()

    def test_read_embeddings_rejects_invalid_vectors(self) -> None:
        """Validate the shape and contents of model responses.
        Reject absent, empty, inconsistent or nonnumeric vectors.
        """
        for reply, count, message in (
            ({}, 1, "missing an embeddings array"),
            ({"embeddings": [[]]}, 1, "nonempty vectors"),
            ({"embeddings": [[1], [1, 2]]}, 2, "different dimensions"),
            ({"embeddings": [[True]]}, 1, "finite numbers"),
            ({"embeddings": [[float("inf")]]}, 1, "finite numbers"),
        ):
            with self.subTest(reply=reply), self.assertRaisesRegex(OllamaError, message):
                _read_embeddings(reply, count)
