"""Launch the MHS/MCP stdio server for LLM clients (Claude / Antigravity / etc.)."""

from mujoco_modeling_agent.mcp_server.server import mcp

if __name__ == "__main__":
    mcp.run()
