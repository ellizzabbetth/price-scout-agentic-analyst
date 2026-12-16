import ast
import asyncio
import json
import logging
import os
import shutil
from contextlib import AsyncExitStack
from typing import Any, List, Dict, TypedDict
from datetime import datetime, timedelta
from pathlib import Path
import re

from dotenv import load_dotenv
from anthropic import Anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


from dotenv import load_dotenv
load_dotenv()

class ToolDefinition(TypedDict):
    name: str
    description: str
    input_schema: dict


class Configuration:
    """Manages configuration and environment variables for the MCP client."""

    def __init__(self) -> None:
        """Initialize configuration with environment variables."""
        self.load_env()
        self.api_key = os.getenv("ANTHROPIC_API_KEY")

    @staticmethod
    def load_env() -> None:
        """Load environment variables from .env file."""
        load_dotenv()

    @staticmethod
    def load_config(file_path: str | Path) -> dict[str, Any]:
        """Load server configuration from JSON file.

        Args:
            file_path: Path to the JSON configuration file.

        Returns:
            Dict containing server configuration.

        Raises:
            FileNotFoundError: If configuration file doesn't exist.
            JSONDecodeError: If configuration file is invalid JSON.
            ValueError: If configuration file is missing required fields.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        config = json.loads(path.read_text(encoding="utf-8"))
        if "mcpServers" not in config or not isinstance(config["mcpServers"], dict):
            raise ValueError("server_config.json must contain an mcpServers object")
        for name, server in config["mcpServers"].items():
            if "command" not in server or "args" not in server:
                raise ValueError(f"Server '{name}' must include command and args")
            if not isinstance(server["args"], list):
                raise ValueError(f"Server '{name}' args must be a list")
        return config

    @property
    def anthropic_api_key(self) -> str:
        """Get the Anthropic API key.

        Returns:
            The API key as a string.

        Raises:
            ValueError: If the API key is not found in environment variables.
        """
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY not found in environment variables")
        return self.api_key


class Server:
    """Manages MCP server connections and tool execution."""

    def __init__(self, name: str, config: dict[str, Any]) -> None:
        self.name = name
        self.config = config
        self.session: ClientSession | None = None
        self._cleanup_lock = asyncio.Lock()
        self.exit_stack = AsyncExitStack()

    async def initialize(self) -> None:
        """Initialize the server connection."""

        command = (
            shutil.which("npx")
            if self.config["command"] == "npx"
            else shutil.which(self.config["command"])
        )
        command = command or self.config["command"]

        if not command:
            raise ValueError("Server command cannot be None.")

        server_env = {**os.environ, **self.config.get("env", {})}
        if self.name == "filesystem":
            node_bin = "/home/student/.local/node-v22.24.0/node-v22.24.0-linux-x64/bin"
            server_env["PATH"] = node_bin + os.pathsep + server_env.get("PATH", "")

        server_params = StdioServerParameters(
            command=command,
            args=self.config.get("args", []),
            env=server_env,
        )

        try:
            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            read, write = stdio_transport

            session = await self.exit_stack.enter_async_context(
                ClientSession(read, write)
            )

            await session.initialize()
            self.session = session

            logger.info("Server '%s' initialized", self.name)

        except Exception:
            logger.exception("Error initializing server %s", self.name)
            await self.cleanup()
            raise
    async def list_tools(self) -> List[ToolDefinition]:
        if not self.session:
            raise RuntimeError(f"Server '{self.name}' is not initialized")
        response = await self.session.list_tools()
        return [
            {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.inputSchema,
            }
            for tool in response.tools
        ]

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        retries: int = 2,
        delay: float = 1.0,
    ) -> Any:
        if not self.session:
            raise RuntimeError(f"Server '{self.name}' is not initialized")
        last_error = None
        for attempt in range(retries + 1):
            try:
                logger.info(
                    "Executing tool '%s' on server '%s' (attempt %s/%s)",
                    tool_name,
                    self.name,
                    attempt + 1,
                    retries + 1,
                )
                return await self.session.call_tool(
                    name=tool_name,
                    arguments=arguments,
                    read_timeout_seconds=timedelta(seconds=60),
                )
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    logger.warning("Tool %s failed on attempt %s; retrying", tool_name, attempt + 1)
                    await asyncio.sleep(delay)
        raise last_error

    async def cleanup(self) -> None:
        async with self._cleanup_lock:
            try:
                await self.exit_stack.aclose()
                self.session = None
            except Exception as exc:
                logger.error("Error during cleanup of server %s: %s", self.name, exc)


class DataExtractor:
    """Handles extraction and storage of structured data from LLM responses."""
    
    def __init__(self, sqlite_server: Server, anthropic_client: Anthropic):
        self.sqlite_server = sqlite_server
        self.anthropic = anthropic_client
        
    async def setup_data_tables(self) -> None:
        """Setup tables for storing extracted data."""
        try:
            
            await self.sqlite_server.execute_tool("write_query", {
                "query": """
                CREATE TABLE IF NOT EXISTS pricing_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_name TEXT NOT NULL,
                    plan_name TEXT NOT NULL,
                    input_tokens REAL,
                    output_tokens REAL,
                    currency TEXT DEFAULT 'USD',
                    billing_period TEXT,  -- 'monthly', 'yearly', 'one-time'
                    features TEXT,  -- JSON array
                    limitations TEXT,
                    source_query TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            })
            
            logging.info("✓ Data extraction tables initialized")
            
        except Exception as e:
            logging.error(f"Failed to setup data tables: {e}")


    async def extract_and_store_data(
        self,
        user_query: str,
        llm_response: str,
        source_url: str = None
    ) -> None:
        """Extract structured pricing data and store it in SQLite."""
        try:
            extraction_prompt = f"""
Extract only explicitly stated pricing information from this text.

User query: {user_query}
Source URL: {source_url or "Not specified"}

Text:
{llm_response}

Return one valid JSON object with exactly this structure:
{{
  "plans": [
    {{
      "company_name": "provider name",
      "plan_name": "model or pricing configuration",
      "input_tokens": null,
      "output_tokens": null,
      "currency": "USD",
      "billing_period": "hourly, monthly, per million tokens, or other",
      "features": [],
      "limitations": "include assumptions and unverified estimates"
    }}
  ]
}}

Rules:
- Return valid JSON only, without Markdown fences.
- Extract at most 8 relevant pricing plans.
- Prioritize providers and models mentioned in the user query.
- Use null for prices or token rates not explicitly provided.
- Do not invent prices or convert GPU hourly prices into token prices.
- Keep each features array to at most 2 short items.
- Keep limitations concise (maximum 120 characters).
- Do not include lengthy hardware specifications or marketing descriptions.
- Return an empty plans array if no extractable pricing data exists.
"""

            extraction_response = await self._get_structured_extraction(
                extraction_prompt
            )

            logging.info("Raw extraction response: %r", extraction_response)

            cleaned = extraction_response.strip()
            cleaned = re.sub(
                r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE
            )
            cleaned = re.sub(r"\s*```$", "", cleaned)

            try:
                pricing_data = json.loads(cleaned)
            except json.JSONDecodeError:
                match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
                if not match:
                    raise ValueError(
                        "No JSON object found in extraction response"
                    )
                pricing_data = json.loads(match.group(0))

            if (
                not isinstance(pricing_data, dict)
                or not isinstance(pricing_data.get("plans"), list)
            ):
                raise ValueError("Extraction JSON must contain a plans list")

            # Escape single quotes in SQL text values.
            def sql_text(value):
                return str(value).replace("'", "''")

            for plan in pricing_data.get("plans", []):
                company_name = plan.get(
                    "company_name",
                    pricing_data.get("company_name", "Unknown")
                )

                input_tokens = plan.get("input_tokens")
                output_tokens = plan.get("output_tokens")

                # Keep numeric fields numeric; use NULL when unavailable.
                input_sql = (
                    str(input_tokens)
                    if isinstance(input_tokens, (int, float))
                    else "NULL"
                )
                output_sql = (
                    str(output_tokens)
                    if isinstance(output_tokens, (int, float))
                    else "NULL"
                )

                await self.sqlite_server.execute_tool(
                    "write_query",
                    {
                        "query": f"""
                        INSERT INTO pricing_plans
                        (
                            company_name,
                            plan_name,
                            input_tokens,
                            output_tokens,
                            currency,
                            billing_period,
                            features,
                            limitations,
                            source_query
                        )
                        SELECT
                            '{sql_text(company_name)}',
                            '{sql_text(plan.get("plan_name", "Unknown Plan"))}',
                            {input_sql},
                            {output_sql},
                            '{sql_text(plan.get("currency", "USD"))}',
                            '{sql_text(plan.get("billing_period", "unknown"))}',
                            '{sql_text(json.dumps(plan.get("features", [])))}',
                            '{sql_text(plan.get("limitations", ""))}',
                            '{sql_text(user_query)}'
                        WHERE NOT EXISTS (
                            SELECT 1
                            FROM pricing_plans
                            WHERE company_name = '{sql_text(company_name)}'
                              AND input_tokens IS {input_sql}
                              AND output_tokens IS {output_sql}
                              AND currency = '{sql_text(plan.get("currency", "USD"))}'
                              AND billing_period = '{sql_text(plan.get("billing_period", "unknown"))}'
                        )
                        """
                    }
                )

            logging.info(
                "Stored %s pricing plans",
                len(pricing_data.get("plans", []))
            )

        except Exception as e:
            logging.exception("Error extracting pricing data: %s", e)




    async def _get_structured_extraction(self, prompt: str) -> str:
        """Use Claude to extract structured pricing data."""
        try:
            response = self.anthropic.messages.create(
                max_tokens=4096,
                model="claude-haiku-5-5",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            # Log response diagnostics.
            logging.info(
                "Structured extraction stop_reason=%s",
                response.stop_reason
            )
            logging.info(
                "Structured extraction content blocks=%s",
                len(response.content)
            )

            text_content = ""

            for content in response.content:
                logging.info(
                    "Structured extraction block type=%s",
                    content.type
                )

                if content.type == "text":
                    text_content += content.text

            logging.info(
                "Structured extraction response length=%s",
                len(text_content)
            )

            if not text_content.strip():
                logging.error(
                    "Structured extraction returned no text"
                )

            if response.stop_reason == "max_tokens":
                logging.warning(
                    "Structured extraction may be truncated (max_tokens reached)"
                )

            logging.info(
                "Structured extraction raw response: %r",
                text_content
            )

            return text_content.strip()

        except Exception as e:
            logging.exception(
                "Error in structured extraction: %s", e
            )
            return ""

class ChatSession:
    """Orchestrates the interaction between user, LLM, and tools."""

    def __init__(self, servers: list[Server], api_key: str) -> None:
        self.servers: list[Server] = servers
        self.anthropic = Anthropic(api_key=api_key, base_url=os.getenv("ANTHROPIC_BASE_URL"))
        self.available_tools: List[ToolDefinition] = []
        self.tool_to_server: Dict[str, str] = {}
        self.sqlite_server: Server | None = None
        self.data_extractor: DataExtractor | None = None

    async def cleanup_servers(self) -> None:
        """Clean up all servers properly."""
        for server in reversed(self.servers):
            try:
                await server.cleanup()
            except Exception as e:
                logging.warning(f"Warning during final cleanup: {e}")


    async def process_query(self, query: str) -> None:
        """Process a user query and extract/store relevant data."""
        messages = [{"role": "user", "content": query}]
        full_response = ""
        source_url = None

        response = self.anthropic.messages.create(
            max_tokens=2024,
            model="claude-haiku-5-5",
            tools=self.available_tools,
            messages=messages,
        )

        process_query = True
        iterations = 0

        while process_query:
            iterations += 1

            if iterations > 10:
                raise RuntimeError("Maximum tool-call iterations reached.")

            assistant_content = []
            tool_results = []

            for content in response.content:
                if content.type == "text":
                    full_response += content.text + "\n"
                    print(content.text)
                    assistant_content.append(content)

                elif content.type == "tool_use":
                    assistant_content.append(content)

                    server_name = self.tool_to_server.get(content.name)
                    server = next(
                        (s for s in self.servers if s.name == server_name),
                        None,
                    )

                    if server is None:
                        raise RuntimeError(
                            f"No MCP server registered for tool: {content.name}"
                        )

                    result = await server.execute_tool(
                        content.name,
                        content.input,
                    )

                    # Convert MCP result content to text for Claude.
                    result_content = "\n".join(
                        item.text
                        for item in getattr(result, "content", [])
                        if getattr(item, "text", None) is not None
                    )

                    if not result_content:
                        result_content = str(result)

                    if source_url is None:
                        source_url = self._extract_url_from_result(
                            result_content
                        )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": content.id,
                        "content": result_content,
                    })

            if tool_results:
                messages.append({
                    "role": "assistant",
                    "content": assistant_content,
                })

                messages.append({
                    "role": "user",
                    "content": tool_results,
                })

                response = self.anthropic.messages.create(
                    max_tokens=2024,
                    model="claude-haiku-5-5",
                    tools=self.available_tools,
                    messages=messages,
                )
            else:
                process_query = False

        if self.data_extractor and full_response.strip():
            await self.data_extractor.extract_and_store_data(
                query,
                full_response.strip(),
                source_url,
            )

    def _extract_url_from_result(self, result_text: str) -> str | None:
        """Extract URL from tool result."""
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
        urls = re.findall(url_pattern, result_text)
        return urls[0] if urls else None

    async def chat_loop(self) -> None:
        """Run an interactive chat loop."""
        print("\nMCP Chatbot with Data Extraction Started!")
        print("Type your queries, 'show data' to view stored data, or 'quit' to exit.")
        
        while True:
            try:
                query = input("\nQuery: ").strip()
        
                if query.lower() == 'quit':
                    break
                elif query.lower() == 'show data':
                    await self.show_stored_data()
                    continue
                    
                await self.process_query(query)
                print("\n")
                    
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")

    async def show_stored_data(self) -> None:
        """Show recently stored data."""
        if not self.sqlite_server:
            logger.info("No database available")
            return
            
        try:
            result = await self.sqlite_server.execute_tool(
                "read_query",
                {"query": "SELECT company_name, plan_name, input_tokens, output_tokens, currency, billing_period FROM pricing_plans ORDER BY id DESC LIMIT 5"},
            )
            print("\nRecently Stored Data:")
            print("=" * 50)
            print("\nPricing Plans:")
            rows = []
            for content_item in getattr(result, "content", []):
                text = getattr(content_item, "text", None)
                if text is None and isinstance(content_item, dict):
                    text = content_item.get("text")
                if isinstance(text, str):
                    try:
                        parsed = json.loads(text)
                        rows.extend(parsed if isinstance(parsed, list) else [parsed])
                    except json.JSONDecodeError:
                        try:
                            parsed = ast.literal_eval(text)
                            rows.extend(parsed if isinstance(parsed, list) else [parsed])
                        except (ValueError, SyntaxError):
                            rows.append({"raw": text})
                elif isinstance(text, list):
                    rows.extend(text)
            if not rows:
                print("  • No pricing plans have been stored yet.")
            for plan in rows:
                if isinstance(plan, dict) and "raw" not in plan:
                    company = plan.get("company_name") or "Unknown"
                    name = plan.get("plan_name") or "Unknown Plan"
                    input_price = plan.get("input_tokens")
                    output_price = plan.get("output_tokens")
                    currency = plan.get("currency") or "Not specified"
                    if str(currency).strip().lower() in ("none", "null", ""):
                        currency = "Not specified"
                    unit = plan.get("billing_period") or "Unit not specified"

                    if input_price is not None or output_price is not None:
                        input_display = (
                            f"${input_price}" if input_price is not None
                            else "Not recorded"
                        )
                        output_display = (
                            f"${output_price}" if output_price is not None
                            else "Not recorded"
                        )
                        print(
                            f"  • {company}: {name}\n"
                            f"    Input: {input_display} | "
                            f"Output: {output_display} {currency}\n"
                            f"    Pricing unit: {unit}"
                        )
                    else:
                        print(
                            f"  • {company}: {name}\n"
                            f"    No token prices recorded.\n"
                            f"    Pricing basis: {unit} "
                            f"(GPU or other non-token pricing)"
                        )
                else:
                    print(f"  • {plan}")
            print("=" * 50)
        except Exception as exc:
            print(f"Error showing data: {exc}")

    async def start(self) -> None:
        """Main chat session handler."""
        try:
            for server in self.servers:
                try:
                    await server.initialize()
                    if "sqlite" in server.name.lower():
                        self.sqlite_server = server
                except Exception as e:
                    logging.error(f"Failed to initialize server: {e}")
                    await self.cleanup_servers()
                    return

            for server in self.servers:
                tools = await server.list_tools()
                self.available_tools.extend(tools)
                for tool in tools:
                    self.tool_to_server[tool["name"]] = server.name

            print(f"\nConnected to {len(self.servers)} server(s)")
            print(f"Available tools: {[tool['name'] for tool in self.available_tools]}")
            
            if self.sqlite_server:
                self.data_extractor = DataExtractor(self.sqlite_server, self.anthropic)
                await self.data_extractor.setup_data_tables()
                print("Data extraction enabled")

            await self.chat_loop()

        finally:
            await self.cleanup_servers()


async def main() -> None:
    """Initialize and run the chat session."""
    config = Configuration()
    
    script_dir = Path(__file__).parent
    config_file = script_dir / "server_config.json"
    
    server_config = config.load_config(config_file)
    
    servers = [Server(name, srv_config) for name, srv_config in server_config["mcpServers"].items()]
    chat_session = ChatSession(servers, config.anthropic_api_key)
    await chat_session.start()


if __name__ == "__main__":
    asyncio.run(main())