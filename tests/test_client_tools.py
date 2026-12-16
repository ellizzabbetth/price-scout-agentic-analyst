
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import starter_client
from starter_client import ChatSession, DataExtractor


# --- MCP Server --------------------------------------------------------------

class FakeSession:
    def __init__(self, failures=0):
        self.failures = failures
        self.calls = []

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="scrape_websites",
                    description="Scrape",
                    inputSchema={"type": "object"},
                )
            ]
        )

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append((name, arguments, read_timeout_seconds))

        if len(self.calls) <= self.failures:
            raise RuntimeError("temporary failure")

        return SimpleNamespace(
            content=[SimpleNamespace(text="ok")]
        )


class ServerTests(unittest.IsolatedAsyncioTestCase):

    async def test_list_tools_needs_session(self):
        server = starter_client.Server("x", {})

        with self.assertRaises(RuntimeError):
            await server.list_tools()

    async def test_list_tools_formats_definitions(self):
        server = starter_client.Server("x", {})
        server.session = FakeSession()

        result = await server.list_tools()

        self.assertEqual(
            result,
            [{
                "name": "scrape_websites",
                "description": "Scrape",
                "input_schema": {"type": "object"},
            }],
        )

    async def test_execute_tool_retries_then_succeeds(self):
        server = starter_client.Server("x", {})
        server.session = FakeSession(failures=1)

        result = await server.execute_tool(
            "t", {"a": 1}, retries=2, delay=0
        )

        self.assertEqual(result.content[0].text, "ok")
        self.assertEqual(len(server.session.calls), 2)
        self.assertEqual(
            server.session.calls[0][2].total_seconds(), 60
        )

    async def test_execute_tool_gives_up_after_retries(self):
        server = starter_client.Server("x", {})
        server.session = FakeSession(failures=5)

        with self.assertRaises(RuntimeError):
            await server.execute_tool("t", {}, retries=2, delay=0)

        self.assertEqual(len(server.session.calls), 3)


# --- DataExtractor -----------------------------------------------------------

class RecordingServer:
    def __init__(self):
        self.queries = []

    async def execute_tool(self, name, arguments):
        self.queries.append((name, arguments["query"]))


class DataExtractorTests(unittest.IsolatedAsyncioTestCase):

    async def test_extract_and_store_escapes_quotes(self):
        sqlite = RecordingServer()
        extractor = DataExtractor(sqlite, anthropic_client=None)

        async def fake_extraction(prompt):
            return json.dumps({
                "company_name": "deepinfra's",
                "plans": [{
                    "plan_name": "DeepSeek-V3",
                    "input_tokens": 0.38,
                    "output_tokens": 0.89,
                    "features": ["fast"],
                    "limitations": "it's rate limited",
                }],
            })

        extractor._get_structured_extraction = fake_extraction

        await extractor.extract_and_store_data(
            "What's the price?", "answer"
        )

        self.assertEqual(len(sqlite.queries), 1)
        name, query = sqlite.queries[0]

        self.assertEqual(name, "write_query")
        self.assertIn("'deepinfra''s'", query)
        self.assertIn("'it''s rate limited'", query)
        self.assertIn("0.38", query)
        self.assertIn("0.89", query)
        self.assertIn("""'["fast"]'""", query)


    async def test_extract_and_store_survives_garbage(self):
        sqlite = RecordingServer()
        extractor = DataExtractor(sqlite, anthropic_client=None)

        async def fake_extraction(prompt):
            return "no json here"

        extractor._get_structured_extraction = fake_extraction

        await extractor.extract_and_store_data("q", "a")

        self.assertEqual(sqlite.queries, [])


# --- ChatSession.process_query ----------------------------------------------

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(tool_id, name, args):
    return SimpleNamespace(
        type="tool_use",
        id=tool_id,
        name=name,
        input=args,
    )


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(
            json.loads(json.dumps(kwargs, default=lambda o: o.__dict__))
        )
        return SimpleNamespace(content=self.responses.pop(0))


class ToolServer:
    def __init__(self, name):
        self.name = name
        self.calls = []

    async def execute_tool(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="text",
                    text=f"{tool_name} result for https://deepinfra.com/pricing",
                )
            ],
            isError=False,
        )


class ProcessQueryTests(unittest.IsolatedAsyncioTestCase):

    async def test_process_query_runs_tool_loop(self):
        scraper = ToolServer("llm_inference")
        session = ChatSession([scraper], api_key="test")
        session.tool_to_server = {
            "extract_scraped_info": "llm_inference"
        }

        fake = FakeMessages([
            [
                text_block("Let me look."),
                tool_block(
                    "t1", "extract_scraped_info",
                    {"identifier": "deepinfra"},
                ),
                tool_block(
                    "t2", "extract_scraped_info",
                    {"identifier": "cloudrift"},
                ),
            ],
            [
                text_block(
                    "DeepInfra charges $0.38 per million input tokens."
                )
            ],
        ])

        session.anthropic = SimpleNamespace(messages=fake)
        stored = {}

        class Extractor:
            async def extract_and_store_data(
                self, query, response, source_url
            ):
                stored.update(
                    query=query,
                    response=response,
                    source_url=source_url,
                )

        session.data_extractor = Extractor()

        with patch("sys.stdout"):
            await session.process_query(
                "How much does deepinfra charge?"
            )

        self.assertEqual(
            scraper.calls,
            [
                (
                    "extract_scraped_info",
                    {"identifier": "deepinfra"},
                ),
                (
                    "extract_scraped_info",
                    {"identifier": "cloudrift"},
                ),
            ],
        )

        self.assertEqual(len(fake.requests), 2)

        second = fake.requests[1]["messages"]

        self.assertEqual(
            [m["role"] for m in second],
            ["user", "assistant", "user"],
        )

        self.assertEqual(
            [r["tool_use_id"] for r in second[2]["content"]],
            ["t1", "t2"],
        )

        self.assertIsInstance(
            second[2]["content"][0]["content"],
            str,
        )
        self.assertIn(
            "https://deepinfra.com/pricing",
            second[2]["content"][0]["content"],
        )

        self.assertEqual(
            fake.requests[1]["model"],
            "claude-haiku-5-5",
        )

        self.assertIn("Let me look.", stored["response"])
        self.assertIn("$0.38", stored["response"])
        self.assertEqual(
            stored["source_url"],
            "https://deepinfra.com/pricing",
        )


    async def test_process_query_text_only_makes_one_call(self):
        session = ChatSession([], api_key="test")
        fake = FakeMessages([[text_block("Hello.")]])

        session.anthropic = SimpleNamespace(messages=fake)

        await session.process_query("hi")

        self.assertEqual(len(fake.requests), 1)

    async def test_show_stored_data_prints_rows(self):
        class Sqlite:
            async def execute_tool(self, name, arguments):
                self_test.assertEqual(name, "read_query")

                rows = [{
                    "company_name": "DeepInfra",
                    "plan_name": "DeepSeek-V3",
                    "input_tokens": 0.38,
                    "output_tokens": 0.89,
                    "currency": "USD",
                }]

                return SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            type="text",
                            text=str(rows),
                        )
                    ]
                )

        self_test = self
        session = ChatSession([], api_key="test")
        session.sqlite_server = Sqlite()

        import io
        from contextlib import redirect_stdout

        output = io.StringIO()

        with redirect_stdout(output):
            await session.show_stored_data()

        out = output.getvalue()

        self.assertIn("Recently Stored Data:", out)
        self.assertIn("• DeepInfra: DeepSeek-V3", out)
        self.assertIn("Input: $0.38 | Output: $0.89 USD", out)










if __name__ == "__main__":
    unittest.main()
